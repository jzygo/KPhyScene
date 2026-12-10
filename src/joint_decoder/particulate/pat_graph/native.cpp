#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <stdexcept>
#include <tuple>
#include <vector>
namespace py = pybind11;
using I = long long;
template<class T> using A = py::array_t<T, py::array::c_style | py::array::forcecast>;
using Entry = std::pair<double, I>;
constexpr double INF = std::numeric_limits<double>::infinity();

// Insert a source into the existing distance-to-set field. Only vertices whose
// nearest-source distance improves are revisited, instead of 512 full searches.
A<I> fps(A<I> offsets, A<I> columns, A<double> lengths, A<I> samples,
         A<double> importance, A<I> components, A<I> quotas) {
    I n=offsets.size()-1, ns=samples.size(), count=0;
    if (importance.size()!=ns || components.size()!=ns || n<1)
        throw std::invalid_argument("invalid geodesic FPS arrays");
    std::vector<std::vector<I>> members(quotas.size());
    for (I i=0;i<ns;++i) {
        I c=components.data()[i];
        if (c<0 || c>=quotas.size() || samples.data()[i]<0 || samples.data()[i]>=n)
            throw std::invalid_argument("invalid FPS component/node");
        members[c].push_back(i);
    }
    for (I c=0;c<quotas.size();++c) {
        if (quotas.data()[c]<0 || quotas.data()[c]>(I)members[c].size())
            throw std::invalid_argument("invalid FPS quota");
        count+=quotas.data()[c];
    }
    A<I> output(count);
    auto op=offsets.data(), cp=columns.data(), sp=samples.data();
    auto lp=lengths.data(), wp=importance.data(); auto out=output.mutable_data();
    {
        py::gil_scoped_release release;
        std::vector<double> best(n,INF);
        std::vector<char> chosen(ns,0);
        I position=0;
        for (I c=0;c<quotas.size();++c) {
            auto &m=members[c];
            if (!quotas.data()[c]) continue;
            I next=m[0];
            for (I i:m) if (wp[i]>wp[next]) next=i;
            for (I t=0;t<quotas.data()[c];++t) {
                I source=sp[next]; out[position++]=next; chosen[next]=1;
                std::priority_queue<Entry,std::vector<Entry>,std::greater<Entry>> heap;
                best[source]=0.; heap.push({0.,source});
                while (!heap.empty()) {
                    auto [d,u]=heap.top(); heap.pop();
                    if (d!=best[u]) continue;
                    for (I e=op[u];e<op[u+1];++e) {
                        I v=cp[e]; double nd=d+lp[e];
                        if (nd<best[v]) { best[v]=nd; heap.push({nd,v}); }
                    }
                }
                double maximum=-1.;
                for (I i:m) if (!chosen[i]) {
                    double score=best[sp[i]]*wp[i];
                    if (score>maximum) {maximum=score;next=i;}
                }
            }
        }
    }
    return output;
}

// Multi-label Dijkstra: settle each (node, anchor) at most once, retaining k
// labels per node. Storage is O(kV), never O(number_of_anchors * V).
py::tuple nearest(A<I> offsets, A<I> columns, A<double> lengths, A<I> sources, int k) {
    I n=offsets.size()-1;
    if (n<1 || k<1) throw std::invalid_argument("invalid nearest anchor query");
    A<I> ids({n,(I)k}); A<float> distances({n,(I)k});
    auto ip=ids.mutable_data(); auto dp=distances.mutable_data();
    std::fill(ip,ip+n*k,-1); std::fill(dp,dp+n*k,(float)INF);
    auto op=offsets.data(),cp=columns.data(); auto lp=lengths.data();
    {
        py::gil_scoped_release release;
        using L=std::tuple<double,I,I>;
        std::priority_queue<L,std::vector<L>,std::greater<L>> heap;
        std::vector<int> counts(n,0);
        for (I a=0;a<sources.size();++a) heap.push({0.,a,sources.data()[a]});
        while (!heap.empty()) {
            auto [d,a,u]=heap.top(); heap.pop();
            if (counts[u]>=k) continue;
            bool seen=false;
            for(int j=0;j<counts[u];++j) seen|=ip[u*k+j]==a;
            if (seen) continue;
            int j=counts[u]++; ip[u*k+j]=a; dp[u*k+j]=(float)d;
            for(I e=op[u];e<op[u+1];++e) {
                I v=cp[e];
                if(counts[v]<k) heap.push({d+lp[e],a,v});
            }
        }
    }
    return py::make_tuple(ids,distances);
}

// Exact distances only for quotient-graph edges. Thread-local stamped buffers
// avoid clearing V entries per source. Stop after all requested targets settle.
A<float> edge_distances(A<I> offsets,A<I> columns,A<double> lengths,A<I> sources,
                        A<I> rows,A<I> targets,int threads) {
    I n=offsets.size()-1,na=sources.size(),ne=targets.size();
    if(rows.size()!=na+1 || threads<1) throw std::invalid_argument("invalid edge query");
    A<float> result(ne); auto out=result.mutable_data();
    std::fill(out,out+ne,(float)INF);
    auto op=offsets.data(),cp=columns.data(),sp=sources.data(),rp=rows.data(),tp=targets.data();
    auto lp=lengths.data();
    {
        py::gil_scoped_release release;
        #pragma omp parallel num_threads(threads)
        {
            std::vector<double> dist(n);
            std::vector<I> stamp(n,-1),wanted(n,-1),wanted_stamp(n,-1);
            #pragma omp for schedule(dynamic,8)
            for(I a=0;a<na;++a) {
                I remaining=rp[a+1]-rp[a];
                if(!remaining) continue;
                for(I e=rp[a];e<rp[a+1];++e) {
                    wanted[sp[tp[e]]]=e; wanted_stamp[sp[tp[e]]]=a;
                }
                std::priority_queue<Entry,std::vector<Entry>,std::greater<Entry>> heap;
                stamp[sp[a]]=a;dist[sp[a]]=0.;heap.push({0.,sp[a]});
                while(!heap.empty() && remaining) {
                    auto [d,u]=heap.top();heap.pop();
                    if(stamp[u]!=a || d!=dist[u]) continue;
                    if(wanted_stamp[u]==a) {out[wanted[u]]=(float)d;--remaining;wanted_stamp[u]=-1;}
                    for(I e=op[u];e<op[u+1];++e) {
                        I v=cp[e]; double nd=d+lp[e];
                        if(stamp[v]!=a || nd<dist[v]) {
                            stamp[v]=a;dist[v]=nd;heap.push({nd,v});
                        }
                    }
                }
            }
        }
    }
    return result;
}

PYBIND11_MODULE(_pat_graph_native,m) {
    m.def("fps",&fps);m.def("nearest",&nearest);m.def("edge_distances",&edge_distances);
}
