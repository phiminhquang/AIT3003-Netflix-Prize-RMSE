// User-parallel temporal SVD++, with movie locks for the shared Q, Y and bias updates.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>
#include <omp.h>

using std::vector;
namespace fs = std::filesystem;
template<class T> vector<T> read_array(fs::path p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("missing " + p.string());
    size_t size = f.tellg();
    vector<T> a(size/sizeof(T));
    f.seekg(0);
    if (!f.read(reinterpret_cast<char*>(a.data()),size)) throw std::runtime_error("read failed");
    return a;
}
int main(int argc, char** argv) {
    if (argc != 9) return 2;
    fs::path dir = argv[1];
    int U=std::stoi(argv[2]), M=std::stoi(argv[3]), K=std::stoi(argv[4]), epochs=std::stoi(argv[5]);
    int threads=std::stoi(argv[6]);
    std::mt19937 rng(std::stoi(argv[7]));
    float reg=std::stof(argv[8]);
    auto ptr=read_array<int64_t>(dir/"ptr");
    auto mov=read_array<int>(dir/"movie"), day=read_array<int>(dir/"day");
    auto rating=read_array<float>(dir/"rating"), val=read_array<float>(dir/"val");
    auto qu=read_array<int>(dir/"qu"), qm=read_array<int>(dir/"qm"), qd=read_array<int>(dir/"qd");
    if(ptr.size()!=size_t(U+1) || size_t(ptr.back())!=rating.size() || mov.size()!=rating.size()
       || day.size()!=rating.size() || qu.size()!=qm.size() || qu.size()!=qd.size() || val.size()>qu.size()) return 3;
    omp_set_num_threads(threads);
    const float mu=std::accumulate(rating.begin(),rating.end(),0.0)/rating.size();
    const int maxday=*std::max_element(day.begin(),day.end());
    vector<int> slot(day.size()), bin(day.size()), freq(day.size()), day_offsets(U+1), all_days, all_counts;
    vector<float> mean_day(U), dev(day.size());
    vector<vector<int>> query(U);
    for(size_t i=0;i<qu.size();++i) query.at(qu[i]).push_back(i);
    auto drift=[](float x){return std::copysign(std::pow(std::abs(x),0.4f),x);};
    auto time_bin=[&](int d){return std::clamp(50*d/(maxday+1),0,49);};
    for(int u=0;u<U;++u) {
        vector<int> ds(day.begin()+ptr[u],day.begin()+ptr[u+1]);
        mean_day[u]=std::accumulate(ds.begin(),ds.end(),0.0)/std::max(size_t(1),ds.size());
        std::sort(ds.begin(),ds.end());
        for(int d:ds) {
            if(all_days.size()==size_t(day_offsets[u]) || d!=all_days.back()) {
                all_days.push_back(d); all_counts.push_back(0);
            }
            ++all_counts.back();
        }
        day_offsets[u+1]=all_days.size();
        for(auto j=ptr[u];j<ptr[u+1];++j) {
            int s=std::lower_bound(all_days.begin()+day_offsets[u],all_days.end(),day[j])-all_days.begin();
            slot[j]=s; dev[j]=drift(day[j]-mean_day[u]); bin[j]=time_bin(day[j]);
            freq[j]=std::min(8,int(std::log(all_counts[s])/std::log(2.2)));
        }
    }
    const size_t uk=size_t(U)*K,mk=size_t(M)*K;
    vector<float> P(uk), A(uk), Q(mk), Y(mk), day_factor(all_days.size()*size_t(K));
    std::normal_distribution<float> norm(0,0.012);
    for(auto& x:P)x=norm(rng);
    for(auto& x:Q)x=norm(rng);
    vector<float> bu(U),au(U),cu(U,1),bi(M),bt(M*50),bf(M*9),bd(all_days.size()),cd(all_days.size());
    vector<omp_lock_t> locks(M);
    for(auto& l:locks)omp_init_lock(&l);
    vector<int> order(U);
    std::iota(order.begin(),order.end(),0);
    float best=100;
    for(int ep=0;ep<epochs;++ep) {
        std::shuffle(order.begin(),order.end(),rng);
        const float decay=std::pow(0.95f,ep), lr=0.008f*decay, lf=(ep<2?0.0f:0.011f)*decay;
        #pragma omp parallel for schedule(dynamic,32)
        for(int i=0;i<U;++i) {
            int u=order[i]; auto s=ptr[u], e=ptr[u+1];
            float inv=1/std::sqrt(float(std::max<int64_t>(1,e-s)));
            vector<float> sum(K), grad(K);
            for(auto j=s;j<e;++j) {
                int m=mov[j];
                omp_set_lock(&locks[m]);
                auto yy=&Y[size_t(m)*K];
                #pragma omp simd
                for(int k=0;k<K;++k)sum[k]+=yy[k]*inv;
                omp_unset_lock(&locks[m]);
            }
            auto p=&P[size_t(u)*K], a=&A[size_t(u)*K];
            for(auto j=s;j<e;++j) {
                int m=mov[j], h=slot[j]; float t=dev[j];
                auto pd=&day_factor[size_t(h)*K], q=&Q[size_t(m)*K];
                omp_set_lock(&locks[m]);
                float dot=0;
                #pragma omp simd reduction(+:dot)
                for(int k=0;k<K;++k)dot+=q[k]*(p[k]+a[k]*t+pd[k]+sum[k]);
                auto& ib=bt[m*50+bin[j]]; auto& fb=bf[m*9+freq[j]];
                float item=bi[m]+ib, scale=cu[u]+cd[h];
                float err=rating[j]-(mu+bu[u]+au[u]*t+bd[h]+item*scale+fb+dot);
                bu[u]+=lr*(err-0.02f*bu[u]); au[u]+=lr*0.006f*(err*t-40*au[u]);
                bd[h]+=lr*(err-0.08f*bd[h]); cu[u]+=lr*0.4f*(err*item-0.05f*(cu[u]-1));
                cd[h]+=lr*0.4f*(err*item-0.1f*cd[h]);
                bi[m]+=lr*(err*scale-0.025f*bi[m]); ib+=lr*0.4f*(err*scale-0.1f*ib);
                fb+=lr*0.5f*(err-0.07f*fb);
                #pragma omp simd
                for(int k=0;k<K;++k) {
                    float g=err*q[k], z=p[k]+a[k]*t+pd[k]+sum[k];
                    q[k]+=lf*(err*z-reg*q[k]); p[k]+=lf*(g-reg*p[k]);
                    a[k]+=lf*0.005f*(g*t-25*a[k]); pd[k]+=lf*0.12f*(g-0.25f*pd[k]);
                    grad[k]+=g;
                }
                omp_unset_lock(&locks[m]);
            }
            for(auto j=s;j<e;++j) {
                int m=mov[j]; auto yy=&Y[size_t(m)*K];
                omp_set_lock(&locks[m]);
                #pragma omp simd
                for(int k=0;k<K;++k)yy[k]+=lf*(grad[k]*inv-reg*yy[k]);
                omp_unset_lock(&locks[m]);
            }
        }
        vector<float> pred(qu.size());
        #pragma omp parallel for schedule(dynamic,64)
        for(int u=0;u<U;++u) {
            if(query[u].empty())continue;
            vector<float> sum(K);
            float inv=1/std::sqrt(float(std::max<int64_t>(1,ptr[u+1]-ptr[u])));
            for(auto j=ptr[u];j<ptr[u+1];++j) {
                auto yy=&Y[size_t(mov[j])*K];
                #pragma omp simd
                for(int k=0;k<K;++k)sum[k]+=inv*yy[k];
            }
            for(int i:query[u]) {
                int m=qm[i],d=qd[i]; float t=drift(d-mean_day[u]);
                auto begin=all_days.begin()+day_offsets[u],end=all_days.begin()+day_offsets[u+1];
                auto hit=std::lower_bound(begin,end,d);
                int h=(hit!=end && *hit==d)?int(hit-all_days.begin()):-1;
                int f=h<0?0:std::min(8,int(std::log(all_counts[h])/std::log(2.2)));
                float scale=cu[u]+(h<0?0:cd[h]), dot=0;
                for(int k=0;k<K;++k) {
                    size_t uk0=size_t(u)*K+k;
                    dot+=Q[size_t(m)*K+k]*(P[uk0]+A[uk0]*t+sum[k]+(h<0?0:day_factor[size_t(h)*K+k]));
                }
                pred[i]=mu+bu[u]+au[u]*t+(h<0?0:bd[h])+(bi[m]+bt[m*50+time_bin(d)])*scale+bf[m*9+f]+dot;
            }
        }
        double loss=0;
        for(size_t i=0;i<val.size();++i)loss+=std::pow(val[i]-std::clamp(pred[i],1.f,5.f),2);
        float score=std::sqrt(loss/val.size());
        std::cout << ep+1 << " " << score << std::endl;
        if(!std::isfinite(score)) throw std::runtime_error("nonfinite validation RMSE");
        if(score<best) {
            std::ofstream out(dir/"best.tmp",std::ios::binary);
            out.write(reinterpret_cast<char*>(pred.data()),pred.size()*sizeof(float));
            out.close(); if(!out) return 4;
            fs::rename(dir/"best.tmp",dir/"best.bin"); best=score;
        }
    }
    for(auto& l:locks)omp_destroy_lock(&l);
}
