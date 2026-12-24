#!/usr/bin/env python3
"""按 GPU 列表运行 ffw2d：每个参数值写入独立目录，所有运行信息汇总到提交目录下的同一个日志。"""

import argparse
import os
import queue
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def parse_gpus(text):
    parts = [p for p in re.split(r'[,\s]+', text.strip()) if p]
    if not parts:
        raise argparse.ArgumentTypeError('--gpus 不能为空')
    gpus = []
    for p in parts:
        if not re.fullmatch(r'\d+', p):
            raise argparse.ArgumentTypeError(f'无效的 GPU 编号: {p!r}')
        gpus.append(int(p))
    return gpus


def update_parameter(path, name, value):
    text = path.read_text(encoding='utf-8')
    pattern = rf'^(\s*{re.escape(name)}\s*=\s*)(.*?)((\s*#.*)?)$'
    match = re.search(pattern, text, flags=re.MULTILINE)
    if not match:
        raise RuntimeError(f'{path} 中找不到参数 {name}')
    current = match.group(2).strip()
    if current.startswith('[') and current.endswith(']') and not str(value).strip().startswith('['):
        value = f'[{value}]'
    new_text, count = re.subn(pattern, rf'\g<1>{value}\g<3>', text, flags=re.MULTILINE)
    if count == 0:
        raise RuntimeError(f'{path} 中找不到参数 {name}')
    path.write_text(new_text, encoding='utf-8')


def referenced_inputs(input_path):
    """从输入文件中收集 gfile_path、density_prof_path、slice_file_* 等引用的本地文件。"""
    found = []
    for line in input_path.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        key, value = line.split('=', 1)
        key = key.strip()
        value = value.split('#', 1)[0].strip()
        if not (key.endswith('_path') or key.startswith('slice_file_')):
            continue
        if not value or value.startswith('['):
            continue
        p = (input_path.parent / value).resolve()
        if p.is_file() and p != input_path.resolve() and p not in found:
            found.append(p)
    return found


def safe_value(value):
    return re.sub(r'[^0-9A-Za-z._+-]+', '_', str(value)).strip('_')


_NUM = r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?'
_RANGE_RE = re.compile(rf'({_NUM}):({_NUM})(?::({_NUM}))?')


def parse_values(tokens):
    values = []
    for token in tokens:
        token = token.strip()
        match = _RANGE_RE.fullmatch(token)
        if not match:
            values.append(token)
            continue
        first, second, third = match.groups()
        if third is None:
            start_s, stop_s, step_s = first, second, None
        else:
            start_s, step_s, stop_s = first, second, third
        tokens_are_int = all(re.fullmatch(r'[+-]?\d+', s)
                             for s in (start_s, stop_s, step_s) if s is not None)
        if tokens_are_int:
            start, stop = int(start_s), int(stop_s)
            step = int(step_s) if step_s is not None else 1
        else:
            start, stop = float(start_s), float(stop_s)
            step = float(step_s) if step_s is not None else 1.0
        if step == 0:
            raise SystemExit(f'--values 步长不能为 0: {token}')
        if (stop - start) * step < 0:
            raise SystemExit(f'--values 范围方向与步长不一致: {token}')
        if tokens_are_int:
            end = stop + (1 if step > 0 else -1)
            values.extend(str(v) for v in range(start, end, step))
        else:
            count = int((stop - start) / step + 1e-9) + 1
            values.extend(f'{start + i * step:g}' for i in range(count))
    return values


def build_dirnames(param, jobs):
    names, used = [], set()
    for index, value in jobs:
        if param and value is not None:
            base = f'{param}-{safe_value(value) or "value"}'
        else:
            base = f'run-{index + 1:03d}'
        name, n = base, 1
        while name in used:
            n += 1
            name = f'{base}-{n}'
        used.add(name)
        names.append(name)
    return names


def fmt_duration(seconds):
    return f'{seconds / 60:.2f} min'


def resolve_omp_threads(cli_value, n_parallel):
    if cli_value is not None:
        return str(cli_value)
    inherited = os.environ.get('OMP_NUM_THREADS', '').strip()
    if re.fullmatch(r'\d+(,\d+)*', inherited):
        return inherited
    return str(max(1, (os.cpu_count() or 2) // n_parallel))


def main():
    ap = argparse.ArgumentParser(
        prog='ffw2d_run',
        description='按 GPU 列表并发运行 ffw2d：每个参数值一个独立目录，日志汇总到提交目录',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''\
示例:
  # 扫描离散值
  ffw2d_run --gpus 0,1 --param turb_m_mode --values 12 18 24 30

  # 范围扫描: 16、17、18
  ffw2d_run --gpus 0,1 --param turb_m_mode --values 16:18

  # 带步长: 16、18
  ffw2d_run --gpus 0,1 --param turb_m_mode --values 16:2:18

  # 浮点范围: 0.005、0.01、0.015、0.02
  ffw2d_run --gpus 0,1 --param turb_delta_ne --values 0.005:0.02:0.005

  # GPU 列表顺序即分配顺序（第一个启动的任务用物理 1 号卡）
  ffw2d_run --gpus 1,0 --param turb_m_mode --values 12 18

  # 不扫参数，同一算例重复运行 2 次
  ffw2d_run --gpus 0,1 --runs 2

  # 指定 OMP 线程数
  ffw2d_run --gpus 0,1 --omp-threads 8 --param turb_m_mode --values 12 18

  # 单算例用多卡（此时任务间串行）
  ffw2d_run --gpus 0,1 --jobs 1 --command "mpirun -np 2 ffw2d"

  # 只查看计划，不实际运行
  ffw2d_run --gpus 0,1 --param turb_m_mode --values 12 18 --dry-run

运行目录命名: <参数>-<数值>，如 turb_m_mode-16；同名目录已存在时直接覆盖。
日志: 提交目录下的 ffw2d_run.log，包含各任务实时输出、各自用时和总用时。
''')
    ap.add_argument('--gpus', required=True, type=parse_gpus,
                    help='GPU 编号列表，按顺序分配，如 0,1 或 1,0')
    ap.add_argument('--param', help='要扫描的输入参数名，如 turb_m_mode')
    ap.add_argument('--values', nargs='+',
                    help='参数值列表；支持范围 16:18（含端点，步长默认 1）'
                         '或 16:2:18（起点:步长:终点），可与离散值混用')
    ap.add_argument('--runs', type=int, help='不扫描参数时重复运行的次数')
    ap.add_argument('--jobs', type=int, help='同时运行的任务数，默认等于 GPU 数')
    ap.add_argument('--omp-threads', type=int,
                    help='每个进程的 OMP_NUM_THREADS；未指定时沿用环境变量，'
                         '都没有则按 CPU 核数/并发数自动设置')
    ap.add_argument('--files', nargs='*', default=[],
                    help='额外复制到运行目录的文件或通配符，如 "*.txt" "ne_2d*.dat"')
    ap.add_argument('--input', default='ffw2d_input.dat', help='模板输入文件名')
    ap.add_argument('--command', default='ffw2d',
                    help='运行命令，默认 ffw2d；需要 MPI 时可用 "mpirun -np 1 ffw2d"')
    ap.add_argument('--log', default='ffw2d_run.log', help='汇总日志文件名，默认 ffw2d_run.log')
    ap.add_argument('--dry-run', action='store_true', help='只打印计划，不运行')
    args = ap.parse_args()

    cwd = Path.cwd()
    template = cwd / args.input
    if not template.is_file():
        sys.exit(f'当前目录下找不到模板输入文件: {template}')

    if args.values:
        if not args.param:
            sys.exit('--values 需要配合 --param 使用')
        if args.runs:
            sys.exit('--values 与 --runs 不能同时使用')
        values = parse_values(args.values)
        if not values:
            sys.exit('--values 解析后为空')
        jobs = list(enumerate(values))
    else:
        jobs = [(i, None) for i in range(args.runs or 1)]

    gpus = args.gpus
    n_parallel = min(args.jobs or len(gpus), len(gpus), len(jobs))
    if n_parallel < 1:
        sys.exit('--jobs 必须 >= 1')
    omp = resolve_omp_threads(args.omp_threads, n_parallel)
    cmd = shlex.split(args.command)

    dirnames = build_dirnames(args.param, jobs)

    log_path = (cwd / args.log).resolve()
    print(f'GPU 列表: {gpus} | 任务数: {len(jobs)} | 并发: {n_parallel} | '
          f'OMP_NUM_THREADS={omp} | 日志: {log_path}', flush=True)

    if args.dry_run:
        for name, (_, value) in zip(dirnames, jobs):
            extra = f'  {args.param}={value}' if args.param else ''
            print(f'  {name}{extra}')
        return 0

    log_fh = log_path.open('a', encoding='utf-8')
    log_lock = threading.Lock()

    def log(message=''):
        with log_lock:
            log_fh.write(message + '\n')
            log_fh.flush()

    start = time.time()
    log('=' * 72)
    log(f'ffw2d 批量运行  开始时间: {time.strftime("%Y-%m-%d %H:%M:%S")}')
    log(f'提交目录: {cwd}')
    log(f'GPU 列表: {gpus} | 并发: {n_parallel} | OMP_NUM_THREADS: {omp}')
    log(f'命令: {" ".join(cmd)} | 参数: {args.param or "-"} | 任务数: {len(jobs)}')
    for name, (_, value) in zip(dirnames, jobs):
        log(f'  {name}' + (f'  {args.param}={value}' if args.param else ''))
    log('=' * 72)

    def run_case(name, value, gpu):
        wd = cwd / name
        if wd.exists():
            shutil.rmtree(wd)
        wd.mkdir(parents=True)
        shutil.copy2(template, wd / template.name)
        for src in referenced_inputs(template):
            shutil.copy2(src, wd / src.name)
        for pat in args.files:
            for src in cwd.glob(pat):
                if src.is_file():
                    shutil.copy2(src, wd / src.name)
        if args.param:
            update_parameter(wd / template.name, args.param, str(value))

        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = str(gpu)
        env['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
        env['OMP_NUM_THREADS'] = omp

        log(f'--- {name} | GPU {gpu} | 开始 {time.strftime("%Y-%m-%d %H:%M:%S")} ---')
        print(f'[{name}] GPU {gpu} 开始', flush=True)
        t0 = time.time()
        proc = subprocess.Popen(cmd, cwd=wd, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, errors='replace',
                                bufsize=1)
        for line in proc.stdout:
            log(f'[{name}] {line.rstrip()}')
        rc = proc.wait()
        elapsed = time.time() - t0
        log(f'--- {name} | GPU {gpu} | 结束 {time.strftime("%Y-%m-%d %H:%M:%S")} '
            f'| 用时 {fmt_duration(elapsed)} | rc={rc} ---')
        return gpu, rc, elapsed

    gpu_q = queue.Queue()
    for g in gpus:
        gpu_q.put(g)

    def worker(name, value):
        gpu = gpu_q.get()
        try:
            return run_case(name, value, gpu)
        except Exception:
            log(f'--- {name} | GPU {gpu} | 失败 ---')
            log(traceback.format_exc().rstrip())
            return gpu, 1, 0.0
        finally:
            gpu_q.put(gpu)

    results = {}
    failures = []
    with ThreadPoolExecutor(max_workers=n_parallel) as pool:
        futures = {pool.submit(worker, name, value): name
                   for name, (_, value) in zip(dirnames, jobs)}
        for fut in as_completed(futures):
            name = futures[fut]
            gpu, rc, elapsed = fut.result()
            results[name] = (gpu, rc, elapsed)
            status = 'OK' if rc == 0 else f'FAILED (rc={rc})'
            print(f'[{name}] GPU {gpu}  {fmt_duration(elapsed)}  {status}', flush=True)
            if rc != 0:
                failures.append(name)

    total = time.time() - start
    log('')
    log('=' * 72)
    log(f'汇总  结束时间: {time.strftime("%Y-%m-%d %H:%M:%S")}  总用时: {fmt_duration(total)}')
    for name, (_, value) in zip(dirnames, jobs):
        gpu, rc, elapsed = results[name]
        status = 'OK' if rc == 0 else f'FAILED (rc={rc})'
        log(f'  {name}  GPU {gpu}  {status}  用时 {fmt_duration(elapsed)}')
    log(f'成功 {len(jobs) - len(failures)} / {len(jobs)}，失败 {len(failures)}')
    log('=' * 72)
    log_fh.close()

    print(f'\n共 {len(jobs)} 个任务，失败 {len(failures)} 个；总用时 {fmt_duration(total)}')
    if failures:
        print('失败目录: ' + ', '.join(failures))
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
