#pragma once
#include <cmath>
#include <limits>

struct AntennaConfig {
    int src_i_inj,local_src_y_down,local_src_y_up;
};

#include <algorithm>
#include <array>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

// Scheme B: host-side geometry in grid units from the configured physical dimensions.
namespace scheme_b {
using Point = std::array<double,2>;
using Polygon = std::vector<Point>;
using Index = std::pair<int,int>;
using Row = std::array<double,5>; // air area, bottom, top, left, right
using Table = std::map<Index,Row>;

inline Polygon clip(const Polygon& p, int axis, double bound, int sign) {
    Polygon out;
    for (size_t k=0; k<p.size(); ++k) {
        const auto &a=p[k], &b=p[(k+1)%p.size()];
        double u=(a[axis]-bound)*sign, v=(b[axis]-bound)*sign;
        if (u>=0) out.push_back(a);
        if ((u>=0)!=(v>=0))
            out.push_back({a[0]+(b[0]-a[0])*u/(u-v),a[1]+(b[1]-a[1])*u/(u-v)});
    }
    return out;
}

inline void addWall(Table& metal, const Polygon& wall) {
    auto bounds=[](const Polygon& p,int d) {
        double lo=p.front()[d],hi=lo;
        for (auto a:p) { lo=std::min(lo,a[d]); hi=std::max(hi,a[d]); }
        return std::pair<int,int>{int(std::floor(lo)),int(std::ceil(hi))};
    };
    auto [x0,x1]=bounds(wall,0);
    for(int i=x0;i<x1;++i) {
        auto q=clip(clip(wall,0,i,1),0,i+1,-1);
        if(q.empty()) continue;
        auto [y0,y1]=bounds(q,1);
        for(int j=y0;j<y1;++j) {
            auto r=clip(clip(q,1,j,1),1,j+1,-1);
            Row part{};
            for(size_t k=0;k<r.size();++k) {
                const auto &a=r[k], &b=r[(k+1)%r.size()];
                part[0]+=(a[0]-i)*(b[1]-j)-(a[1]-j)*(b[0]-i);
                for(int d=0;d<2;++d) for(int h=0;h<2;++h) {
                    double line=(d?j:i)+h;
                    if(std::abs(a[d]-line)<1e-10 && std::abs(b[d]-line)<1e-10)
                        part[(d?1:3)+h]+=std::abs(a[1-d]-b[1-d]);
                }
            }
            part[0]=std::abs(part[0])/2;
            if(part[0]<1e-13) continue;
            auto& dst=metal[{i,j}];
            for(int k=0;k<5;++k) dst[k]+=part[k];
        }
    }
}

struct Profile {
    std::vector<double> y,m;
    explicit Profile(const std::vector<double>& knots):y(knots),m(y.size()) {
        std::vector<double> upper(y.size());
        for(size_t i=1;i+1<y.size();++i) {
            upper[i]=1/(4-upper[i-1]);
            m[i]=(6*(y[i+1]-2*y[i]+y[i-1])-m[i-1])*upper[i];
        }
        for(size_t i=y.size()-2;i>0;--i) m[i]-=upper[i]*m[i+1];
    }
    double operator()(double u) const {
        double x=u*(y.size()-1);
        size_t i=std::min(y.size()-2,size_t(x));
        double b=x-i,a=1-b;
        return a*y[i]+b*y[i+1]+((a*a*a-a)*m[i]+(b*b*b-b)*m[i+1])/6;
    }
};

struct Guide {
    int cx,cy,port,half,wall,length,lead,bend,flareStep,bendStep;
    double angle,flare,ratio;
};


// O polarization: Ez lives on nodes, not the Hz cell centres used by X.
// Intersect each convex wall strip with both families of Yee grid lines.
// For each edge store distances to the first PEC hit from either endpoint.
struct OBoundary {
    using Edge=std::array<int,3>;  // lower node i,j and direction (0=x, 1=y)
    std::map<Index,bool> metal;
    std::map<Edge,std::array<double,2>> distance;
    void add(const Polygon& wall,int cx,int cy){
        constexpr double tol=1.e-8;
        for(int d=0;d<2;++d){
            int t=1-d;
            double low=wall[0][t],high=low;
            for(auto p:wall){low=std::min(low,p[t]);high=std::max(high,p[t]);}
            for(int k=int(std::ceil(low-tol));k<=std::floor(high+tol);++k){
                double lo=1.e30,hi=-lo;
                auto hit=[&](double x){lo=std::min(lo,x);hi=std::max(hi,x);};
                for(size_t n=0;n<wall.size();++n){
                    auto p=wall[n],q=wall[(n+1)%wall.size()];
                    if(std::abs(p[t]-k)<=tol)hit(p[d]);
                    if((p[t]-k)*(q[t]-k)<0)
                        hit(p[d]+(k-p[t])*(q[d]-p[d])/(q[t]-p[t]));
                }
                if(hi<lo)continue;
                auto node=[&](int x){return Index{cx+(d?k:x),cy+(d?x:k)};};
                for(int x=int(std::ceil(lo-tol));x<=std::floor(hi+tol);++x)
                    metal[node(x)]=true;
                for(int x=int(std::floor(lo));x<hi;++x){
                    auto [i,j]=node(x);
                    auto& dist=distance.try_emplace(Edge{i,j,d},std::array<double,2>{1,1}).first->second;
                    dist[0]=std::min(dist[0],std::max(0.,lo-x));
                    dist[1]=std::min(dist[1],std::max(0.,x+1-hi));
                }
            }
        }
    }
    template<class Mask> std::map<Index,std::array<float,2>> finish(
        Mask& mask,int nx,int ny,double limit) {
        for(auto& e:metal){
            auto [i,j]=e.first;
            if(i>=0&&i<nx&&j>=0&&j<ny)mask(i,j)=1;
        }
        // A sub-grid metal tip may cross an edge with both nodes outside.
        // Close it at the nearer endpoint; never connect air across metal.
        for(auto& [edge,dist]:distance){
            auto [i,j,d]=edge;
            int u=i+1-d,v=j+d;
            if(i<0||j<0||u>=nx||v>=ny||mask(i,j)||mask(u,v))continue;
            if(dist[0]<dist[1])mask(i,j)=1;else mask(u,v)=1;
        }
        std::map<Index,double> excess;
        std::map<Edge,double> extra;
        for(auto& [edge,dist]:distance){
            auto [i,j,d]=edge;
            int u=i+1-d,v=j+d;
            if(i<0||j<0||u>=nx||v>=ny||bool(mask(i,j))==bool(mask(u,v)))continue;
            double delta=1/std::max(1.e-8,dist[mask(i,j)?1:0])-1;
            if(delta<=1.e-8)continue;
            extra[edge]=delta;
            excess[mask(i,j)?Index{u,v}:Index{i,j}]+=delta;
        }
        std::map<Index,std::array<float,2>> result;
        // Bound the diagonal of the vacuum Ez stencil. Keep air-air
        // couplings unmodified and limit only the PEC-facing gradients.
        const double budget=std::clamp(limit,4.,7.9)-4.;
        for(auto& [edge,delta]:extra){
            auto [i,j,d]=edge;
            double sum=excess.at(mask(i,j)?Index{i+1-d,j+d}:Index{i,j});
            auto& w=result.try_emplace(Index{i,j},std::array<float,2>{1,1}).first->second;
            w[d]=float(1+delta*std::min(1.,budget/sum));
        }
        return result;
    }
};

inline Table generate(const Guide& g,int nx,int& center,const Profile* profile,OBoundary* ob=nullptr) {
    const double pi=std::acos(-1.),theta=g.angle*(pi/180);
    const double c=std::cos(theta),s=std::sin(theta),m=std::tan(theta);
    const double lead=g.lead;
    double L=g.bend;
    double shift=m*(lead+L/2);
    if(std::abs(shift)>std::numeric_limits<int>::max()/2) throw std::runtime_error("Guide displacement out of range");
    const int drop=int(std::round(shift));
    // Snap the port to a Yee row. At small angles use a smooth residual
    // displacement instead of collapsing the length of the bend.
    if(drop && 2*(drop/m-lead)>=g.bend/2.) L=2*(drop/m-lead);
    double residual=drop-m*(lead+L/2);
    center=g.cy-drop;
    if(2*lead+L+1>=g.port-g.cx) throw std::runtime_error("No straight guide before port: check R, bend and offset");
    Table metal;
    for(int sign:{-1,1}) {
        auto flare=[&](double x,double thickness)->Point {
            double u=x/g.length;
            double y=sign*(g.half+g.length*std::sin(g.flare*pi/180)*(profile?(*profile)(u):u)+thickness);
            return {-x*c+y*s,x*s+y*c};
        };
        auto bend=[&](double x,double thickness)->Point {
            double u=std::clamp((x-lead)/L,0.,1.);
            double dy=-m*(1+std::cos(pi*u))/2-residual*6*u*(1-u)/L;
            double y=-m*(std::min(x,lead)+L*(u+std::sin(pi*u)/pi)/2)-residual*u*u*(3-2*u);
            double q=std::min({1.,x/lead,std::max(0.,(2*lead+L-x)/lead)});
            double h=g.half-g.half*(1-g.ratio)/2*(1-std::cos(pi*q));
            double v=sign*(h+thickness)/std::hypot(1.,dy);
            return {x-dy*v,y+v};
        };
        auto strip=[&](auto edge,int a,int b) {
            Polygon wall{edge(a,0),edge(b,0),edge(b,g.wall),edge(a,g.wall)};
            addWall(metal,wall);
            if(ob)ob->add(wall,g.cx,g.cy);
        };
        for(int x=0;x<g.length;x+=g.flareStep) strip(flare,x,std::min(x+g.flareStep,g.length));
        int end=int(std::ceil(2*lead+L)),last=0;
        for(int x=g.bendStep;x<end;x+=g.bendStep) { strip(bend,last,x); last=x; }
        strip(bend,last,end+1);
        strip(bend,end+1,nx-g.cx);
    }
    const int cx=g.cx,cy=g.cy;
    Table air;
    const Row open{1,1,1,1,1};
    for(auto& [index,row]:metal) {
        for(auto& x:row) {
            x=1-x;
            if(!(x>=-1e-8 && x<=1+1e-8)) throw std::runtime_error("TX wall overlap");
            x=x<1e-9?0:(x>1-1e-9?1:x);
        }
        if(row!=open) air[{cx+index.first,cy+index.second}]=row;
    }
    // The air cell across an exactly grid-aligned lip needs the same open length.
    const int neighbors[4][4]={{1,0,4,3},{-1,0,3,4},{0,1,2,1},{0,-1,1,2}};
    for(auto& [index,row]:air) {
        if(!row[0]) continue;
        for(auto& [di,dj,k,h]:neighbors) {
            Index key{index.first+di,index.second+dj};
            if(key.first>=nx) continue;
            auto it=air.find(key);
            if(it==air.end() && row[k]==1) continue;
            auto& other=air.try_emplace(key,open).first->second;
            if(other[0] && std::abs(row[k]-other[h])>1e-9)
                row[k]=other[h]=std::min(row[k],other[h]);
        }
    }
    return air;
}

// Closed-form clipping for a straight linear receive horn. Preserve the
// original nodal current mask, distinct from the cell-centred magnetic mask.
inline Table straightReceiver(const Guide& g,int nx,int ny,int pml,double physicalCells,Table& nodes) {
        const int cx=g.cx,cy=g.cy;
        struct Cell{double v=1,b=1,t=1,l=1,r=1;};
        auto pos=[](double a){return a>0?a:0.;};
        auto edge=[](double a){return std::min(1.,std::max(0.,a));};
        double slope=std::sin(g.flare*std::acos(-1.)/180);
        auto area=[&](double a){return (pos(a)*pos(a)-pos(a-slope)*pos(a-slope)
                -pos(a-1)*pos(a-1)+pos(a-1-slope)*pos(a-1-slope))/(2*slope);};

        int radius=g.half+g.wall+int(std::ceil(g.length*slope))+2;
        if(cx-g.length-1<pml || cy-radius<pml || cy+radius>=ny-pml)
            throw std::runtime_error("Receive aperture outside interior");
        Table rows;
        std::map<Index,Cell> cells;
        auto at=[&](int i,int j)->Cell&{return cells[{i,j}];};
        for(int i=cx-g.length;i<nx;++i) {
            int extent=i>=cx?g.half+g.wall:radius;
            double span=g.half+std::max(0,cx-i)*slope;
            for(int j=cy-extent;j<=cy+extent;++j) {
                int d=std::abs(j-cy);
                if(cx-i<=physicalCells && d>=span+1 && d<span+g.wall) nodes[{i,j}]={};
                double y=std::abs(j+.5-cy)-.5;
                if(i>=cx) {
                    if(y>=g.half && y<g.half+g.wall) {
                        rows[{i,j}]={};
                        if(i==cx) at(i,j)={0,0,0,0,0};
                    }
                    continue;
                }
                double a=span-y;
                if(a+g.wall<=0 || a>=1+slope) continue;
                auto& c=at(i,j);
                if(slope==0) { c={0,0,0,0,0}; continue; }
                if(a+g.wall>=1+slope && a<=0)c={0,0,0,0,0};
                else{
                        bool inner=a>0;
                        double z=inner?a:a+g.wall;
                        c={area(z),edge(z/slope),edge((z-1)/slope),edge(z),edge(z-slope)};
                        if(!inner)c={1-c.v,1-c.b,1-c.t,1-c.l,1-c.r};
                        if(j<cy)std::swap(c.b,c.t);
                }
                if(c.v<1e-10)c={0,0,0,0,0};

            }
        }
        for(int i=cx-g.length-1;i<cx;++i)for(int j=cy-radius;j<cy+radius;++j){
            Cell c=at(i,j);
            if(c.v==0){rows[{i,j}]={};continue;}
            c.b=std::min(c.b,at(i,j-1).t); c.t=std::min(c.t,at(i,j+1).b);
            c.l=std::min(c.l,at(i-1,j).r); c.r=std::min(c.r,at(i+1,j).l);
            if(c.v!=1 || c.b!=1 || c.t!=1 || c.l!=1 || c.r!=1)
                rows[{i,j}]={c.v,c.b,c.t,c.l,c.r};
        }
        return rows;
}
} // namespace scheme_b
