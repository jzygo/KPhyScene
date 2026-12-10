// CPU CSR bounded Dijkstra and component-aware weighted FPS. No torch dependency.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <vector>
#include <queue>
#include <limits>
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <array>
#include <unordered_map>
namespace py = pybind11;
using I = long long;
template<class T> using A = py::array_t<T, py::array::c_style | py::array::forcecast>;

// Gather neighborhoods without allocating [queries, neighbors, xyz] temporaries.
// Keep the original two-pass, float64 centered covariance and NumPy eigensolver.
py::tuple curvature_moments(A<double> points, A<double> normals,
                            A<double> queries, A<double> query_normals,
                            A<I> neighbors, A<I> scales, int threads) {
    const I n=points.shape(0), nq=queries.shape(0), ns=scales.size();
    if (points.ndim()!=2 || points.shape(1)!=3 || normals.ndim()!=2 ||
        normals.shape(0)!=n || normals.shape(1)!=3 || queries.ndim()!=2 ||
        queries.shape(1)!=3 || query_normals.ndim()!=2 || query_normals.shape(0)!=nq ||
        query_normals.shape(1)!=3 || neighbors.ndim()!=2 || neighbors.shape(0)!=nq || threads<1)
        throw std::invalid_argument("invalid curvature neighborhood shape");
    const I k=neighbors.shape(1);
    auto p=points.data(); auto normal=normals.data(); auto q=queries.data();
    auto qn=query_normals.data(); auto ids=neighbors.data(); auto sp=scales.data();
    for (I s=0;s<ns;++s) if (sp[s]<1) throw std::invalid_argument("invalid curvature scale");
    for (I j=0;j<neighbors.size();++j) if (ids[j]>=n)
        throw std::invalid_argument("curvature neighbor outside point cloud");
    py::array_t<double> covariance({nq,ns,(I)3,(I)3}), dispersion({nq,ns});
    py::array_t<I> counts({nq,ns});
    auto cov=covariance.mutable_data(); auto disp=dispersion.mutable_data();
    auto count=counts.mutable_data();
    {
        py::gil_scoped_release release;
        #pragma omp parallel for num_threads(threads) schedule(static)
        for (I row=0;row<nq;++row) {
            for (I s=0;s<ns;++s) {
                const I width=std::min(k,sp[s]);
                I valid=0; double center[3]={}, spread=0.;
                for (I j=0;j<width;++j) {
                    I id=ids[row*k+j]; if (id<0) continue;
                    ++valid;
                    for (int a=0;a<3;++a) center[a]+=p[3*id+a]-q[3*row+a];
                    double dot=0.;
                    for (int a=0;a<3;++a) dot+=qn[3*row+a]*normal[3*id+a];
                    spread+=1.-std::min(1.,std::abs(dot));
                }
                const double denominator=std::max<I>(1,valid);
                for (double &value:center) value/=denominator;
                double matrix[9]={};
                for (I j=0;j<width;++j) {
                    I id=ids[row*k+j]; if (id<0) continue;
                    double local[3];
                    for (int a=0;a<3;++a) local[a]=(p[3*id+a]-q[3*row+a])-center[a];
                    for (int a=0;a<3;++a) for (int b=0;b<3;++b)
                        matrix[3*a+b]+=local[a]*local[b];
                }
                for (int a=0;a<9;++a) cov[(row*ns+s)*9+a]=matrix[a]/denominator;
                count[row*ns+s]=valid; disp[row*ns+s]=spread/denominator;
            }
        }
    }
    return py::make_tuple(covariance,dispersion,counts);
}

struct EdgeHash {
    size_t operator()(const std::pair<I,I> &edge) const {
        return std::hash<I>{}(edge.first) ^ (std::hash<I>{}(edge.second)+0x9e3779b9+
            (std::hash<I>{}(edge.first)<<6)+(std::hash<I>{}(edge.first)>>2));
    }
};

// Preserve first-seen edge order and face-pair order, including nonmanifold edges.
py::tuple sharp_edges(A<I> faces, A<double> normals, double lower, double upper) {
    if (faces.ndim()!=2 || faces.shape(1)!=3 || normals.ndim()!=2 ||
        normals.shape(0)!=faces.shape(0) || normals.shape(1)!=3)
        throw std::invalid_argument("invalid sharp edge geometry");
    struct Edge {I a,b; std::vector<I> faces;};
    std::vector<Edge> edges;
    std::unordered_map<std::pair<I,I>,size_t,EdgeHash> lookup;
    lookup.reserve(faces.shape(0)*2);
    std::vector<std::array<I,2>> selected;
    std::vector<std::array<double,3>> averaged;
    std::vector<size_t> selected_edges;
    auto fp=faces.data(); auto np=normals.data();
    {
        py::gil_scoped_release release;
        for (I face=0;face<faces.shape(0);++face) for (int side=0;side<3;++side) {
            I a=fp[3*face+side],b=fp[3*face+(side+1)%3];
            if (a>b) std::swap(a,b);
            auto [it,inserted]=lookup.emplace(std::make_pair(a,b),edges.size());
            if (inserted) edges.push_back({a,b,{}});
            edges[it->second].faces.push_back(face);
        }
        for (size_t e=0;e<edges.size();++e) {
            const auto &edge=edges[e]; bool found=false;
            for (size_t i=0;i<edge.faces.size() && !found;++i)
                for (size_t j=i+1;j<edge.faces.size();++j) {
                    const double *a=np+3*edge.faces[i],*b=np+3*edge.faces[j];
                    double dot=0.,na=0.,nb=0.;
                    for (int d=0;d<3;++d) {dot+=a[d]*b[d];na+=a[d]*a[d];nb+=b[d]*b[d];}
                    if (lower<dot && dot<upper && std::sqrt(na)>1e-8 && std::sqrt(nb)>1e-8) {
                        selected.push_back({edge.a,edge.b});
                        averaged.push_back({(a[0]+b[0])/2,(a[1]+b[1])/2,(a[2]+b[2])/2});
                        selected_edges.push_back(e); found=true; break;
                    }
                }
        }
    }
    py::array_t<I> output_edges({(I)selected.size(),(I)2});
    py::array_t<double> output_normals({(I)selected.size(),(I)3});
    py::list adjacent;
    for (size_t i=0;i<selected.size();++i) {
        std::copy(selected[i].begin(),selected[i].end(),output_edges.mutable_data()+2*i);
        std::copy(averaged[i].begin(),averaged[i].end(),output_normals.mutable_data()+3*i);
        const auto &fs=edges[selected_edges[i]].faces;
        py::array_t<I> a(fs.size()); std::copy(fs.begin(),fs.end(),a.mutable_data()); adjacent.append(a);
    }
    return py::make_tuple(output_edges,output_normals,adjacent);
}

py::tuple nearest(A<I> offsets, A<I> columns, A<double> weights,
                  A<I> queries, A<I> targets, int k, bool exclude_self, int threads) {
    const I n = targets.size(), nq = queries.size();
    if (k < 1 || offsets.size() != n+1 || columns.size() != weights.size())
        throw std::invalid_argument("invalid CSR/target shape");
    auto op = offsets.data(); auto cp = columns.data(); auto wp = weights.data();
    auto qp = queries.data(); auto tp = targets.data();
    py::array_t<I> ids({nq, (I)k}); py::array_t<float> distances({nq, (I)k});
    auto ip = ids.mutable_data(); auto dp = distances.mutable_data();
    std::fill(ip, ip+nq*k, -1);
    std::fill(dp, dp+nq*k, std::numeric_limits<float>::infinity());
    {
      py::gil_scoped_release release;
      #pragma omp parallel num_threads(threads)
      {
        std::vector<double> dist(n);
        std::vector<I> stamp(n, -1);
        using Entry = std::pair<double, I>;
        #pragma omp for schedule(dynamic, 16)
        for (I row = 0; row < nq; ++row) {
            I source = qp[row];
            if (source < 0 || source >= n) continue;
            std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> heap;
            stamp[source] = row; dist[source] = 0.; heap.push({0., source});
            int found = 0;
            while (!heap.empty()) {
                auto [d, u] = heap.top(); heap.pop();
                if (d != dist[u]) continue;
                if (tp[u] >= 0 && !(exclude_self && u == source)) {
                    ip[row*k+found] = tp[u]; dp[row*k+found] = (float)d;
                    if (++found == k) break;
                }
                for (I e = op[u]; e < op[u+1]; ++e) {
                    I v = cp[e]; double nd = d + wp[e];
                    if (stamp[v] != row || nd < dist[v]) {
                        stamp[v] = row; dist[v] = nd; heap.push({nd, v});
                    }
                }
            }
        }
      }
    }
    return py::make_tuple(ids, distances);
}

// Pooling and anchor-graph queries have the same source and edge weights.
// Settle each vertex once, collecting both target sets in the original
// (distance, vertex ID) order. This preserves ties and float64 path sums.
py::tuple anchor_nearest(A<I> offsets, A<I> columns, A<double> weights,
                         A<I> queries, A<I> samples, A<I> anchors,
                         int pool_k, int graph_k, int threads,
                         bool pool_exclude_self=false, bool graph_exclude_self=true) {
    const I n = samples.size(), nq = queries.size();
    if (pool_k < 1 || graph_k < 1 || threads < 1 || anchors.size() != n ||
        offsets.size() != n+1 || columns.size() != weights.size())
        throw std::invalid_argument("invalid anchor neighborhood shape");
    auto op=offsets.data(); auto cp=columns.data(); auto wp=weights.data();
    auto qp=queries.data(); auto sp=samples.data(); auto ap=anchors.data();
    py::array_t<I> pool_ids({nq,(I)pool_k}), graph_ids({nq,(I)graph_k});
    py::array_t<float> pool_dist({nq,(I)pool_k}), graph_dist({nq,(I)graph_k});
    auto pi=pool_ids.mutable_data(); auto gi=graph_ids.mutable_data();
    auto pd=pool_dist.mutable_data(); auto gd=graph_dist.mutable_data();
    std::fill(pi,pi+nq*pool_k,-1); std::fill(gi,gi+nq*graph_k,-1);
    std::fill(pd,pd+nq*pool_k,std::numeric_limits<float>::infinity());
    std::fill(gd,gd+nq*graph_k,std::numeric_limits<float>::infinity());
    {
      py::gil_scoped_release release;
      #pragma omp parallel num_threads(threads)
      {
        std::vector<double> dist(n);
        std::vector<I> stamp(n,-1);
        using Entry=std::pair<double,I>;
        #pragma omp for schedule(dynamic,16)
        for (I row=0;row<nq;++row) {
            I source=qp[row];
            if (source<0 || source>=n) continue;
            std::priority_queue<Entry,std::vector<Entry>,std::greater<Entry>> heap;
            stamp[source]=row;dist[source]=0.;heap.push({0.,source});
            int pc=0,gc=0;
            while (!heap.empty()) {
                auto [d,u]=heap.top();heap.pop();
                if (d!=dist[u]) continue;
                if (pc<pool_k && sp[u]>=0 && !(pool_exclude_self && u==source)) {
                    pi[row*pool_k+pc]=sp[u];pd[row*pool_k+pc++]=(float)d;
                }
                if (gc<graph_k && ap[u]>=0 && !(graph_exclude_self && u==source)) {
                    gi[row*graph_k+gc]=ap[u];gd[row*graph_k+gc++]=(float)d;
                }
                if (pc==pool_k && gc==graph_k) break;
                for (I e=op[u];e<op[u+1];++e) {
                    I v=cp[e];double nd=d+wp[e];
                    if (stamp[v]!=row || nd<dist[v]) {
                        stamp[v]=row;dist[v]=nd;heap.push({nd,v});
                    }
                }
            }
        }
      }
    }
    return py::make_tuple(pool_ids,pool_dist,graph_ids,graph_dist);
}

py::array_t<I> fps(A<float> points, A<float> weights, A<I> groups, A<I> quotas) {
    I n = points.shape(0), count = 0;
    for (I c=0; c<quotas.size(); ++c) count += quotas.data()[c];
    py::array_t<I> result(count); auto out = result.mutable_data();
    const auto p=points.data(); const auto w=weights.data();
    std::vector<std::vector<I>> members(quotas.size());
    for (I i=0; i<n; ++i) members[groups.data()[i]].push_back(i);
    {
      py::gil_scoped_release release;
      I output = 0;
      for (I c=0; c<quotas.size(); ++c) {
        auto &m = members[c]; I q = quotas.data()[c];
        if (!q) continue;
        if (q > (I)m.size()) throw std::invalid_argument("FPS quota exceeds component size");
        std::vector<double> best(m.size(), std::numeric_limits<double>::infinity());
        I chosen=0;
        for (I j=1; j<(I)m.size(); ++j) if (w[m[j]] > w[m[chosen]]) chosen=j;
        for (I t=0; t<q; ++t) {
          I idx=m[chosen]; out[output++]=idx; best[chosen]=-1.;
          double maxscore=-1.; I next=0;
          for (I j=0; j<(I)m.size(); ++j) {
            if (best[j]<0.) continue;
            I v=m[j]; double d=0.;
            for(int a=0;a<3;++a) {double z=p[3*v+a]-p[3*idx+a];d+=z*z;}
            best[j]=std::min(best[j],d);
            double score=best[j]*w[v]*w[v];
            if(score>maxscore) {maxscore=score;next=j;}
          }
          chosen=next;
        }
      }
    }
    return result;
}
// Exact requested distances up to a radius. Each source shares one search.
py::array_t<float> bounded_pairs(A<I> offsets, A<I> columns, A<double> weights,
                                A<I> sources, A<I> rows, A<I> targets,
                                double radius, int threads) {
    const I n=offsets.size()-1, nq=sources.size(), np=targets.size();
    if (n<1 || rows.size()!=nq+1 || radius<=0 || threads<1 ||
        columns.size()!=weights.size() || rows.data()[nq]!=np)
        throw std::invalid_argument("invalid bounded pair query");
    auto op=offsets.data(); auto cp=columns.data(); auto wp=weights.data();
    auto sp=sources.data(); auto rp=rows.data(); auto tp=targets.data();
    py::array_t<float> output(np); auto out=output.mutable_data();
    std::fill(out,out+np,std::numeric_limits<float>::infinity());
    {
        py::gil_scoped_release release;
        #pragma omp parallel num_threads(threads)
        {
            std::vector<double> dist(n);
            std::vector<I> stamp(n,-1), wanted(n,-1), wanted_stamp(n,-1);
            using Entry=std::pair<double,I>;
            #pragma omp for schedule(dynamic,16)
            for (I row=0;row<nq;++row) {
                I source=sp[row];
                if (source<0 || source>=n) continue;
                I remaining=rp[row+1]-rp[row];
                for (I p=rp[row];p<rp[row+1];++p) {
                    if (tp[p]<0 || tp[p]>=n) continue;
                    wanted[tp[p]]=p; wanted_stamp[tp[p]]=row;
                }
                std::priority_queue<Entry,std::vector<Entry>,std::greater<Entry>> heap;
                stamp[source]=row;dist[source]=0.;heap.push({0.,source});
                while (!heap.empty() && remaining) {
                    auto [d,u]=heap.top();heap.pop();
                    if (d>radius) break;
                    if (stamp[u]!=row || d!=dist[u]) continue;
                    if (wanted_stamp[u]==row) {
                        out[wanted[u]]=(float)d;
                        wanted_stamp[u]=-1; --remaining;
                    }
                    for (I e=op[u];e<op[u+1];++e) {
                        I v=cp[e]; double nd=d+wp[e];
                        if (nd<=radius && (stamp[v]!=row || nd<dist[v])) {
                            stamp[v]=row;dist[v]=nd;heap.push({nd,v});
                        }
                    }
                }
            }
        }
    }
    return output;
}

PYBIND11_MODULE(_part_geometry_native, m) {
    m.def("curvature_moments", &curvature_moments);
    m.def("sharp_edges", &sharp_edges);
    m.def("nearest", &nearest); m.def("fps", &fps);
    m.def("anchor_nearest", &anchor_nearest,
          py::arg("offsets"), py::arg("columns"), py::arg("weights"),
          py::arg("queries"), py::arg("samples"), py::arg("anchors"),
          py::arg("pool_k"), py::arg("graph_k"), py::arg("threads"),
          py::arg("pool_exclude_self")=false, py::arg("graph_exclude_self")=true);
    m.def("bounded_pairs", &bounded_pairs);
}
