// Adapter around the unchanged CacheSim policy headers, not replacements.
// This reports object-cache hit ratios. It does not fabricate disk latency.
#include <algorithm>
#include <cassert>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;
#include "cache/cache.hpp"
#include "cache/fifo.hpp"
#include "cache/lru.hpp"
#include "cache/lfu.hpp"
#include "cache/2q.hpp"
#include "cache/lirs.h"
#include "cache/tinylfu/tinylfu.hpp"

template<template<typename> class Policy>
long long run_basic(const vector<long long>& trace, size_t capacity) {
    caches::fixed_sized_cache<long long, bool, Policy> cache(capacity);
    long long hits=0;
    for (auto key:trace) {
        hits += cache.Cached(key);
        cache.Put(key, false);
    }
    return hits;
}

int main(int argc, char** argv) {
    if(argc!=4) { cerr<<"usage: cache_replay trace.csv capacity policy\n"; return 2; }
    string path=argv[1], policy=argv[3];
    size_t capacity=stoull(argv[2]);
    if(capacity<10 || capacity>100000) throw invalid_argument("capacity out of bounded range");
    ifstream file(path);
    if(!file) throw runtime_error("could not open trace");
    string line;
    getline(file,line);  // Timestamp,ID,Size
    vector<long long> trace;
    while(getline(file,line)) {
        stringstream ss(line);
        string ts, id;
        getline(ss,ts,','); getline(ss,id,',');
        long double key=stold(id);
        if(key<0 || key>9e18L) throw invalid_argument("ID outside signed 64bit");
        trace.push_back(llround(key));
        if(trace.size()>25000) throw invalid_argument("trace exceeds 25000-record resource cap");
    }
    if(trace.empty()) throw invalid_argument("empty trace");
    auto start=chrono::steady_clock::now();
    long long hits=0;
    if(policy=="FIFO") hits=run_basic<caches::FIFO>(trace,capacity);
    else if(policy=="LRU") hits=run_basic<caches::LRU>(trace,capacity);
    else if(policy=="LFU") hits=run_basic<caches::LFU>(trace,capacity);
    else if(policy=="2Q") {
        cache_2q<long long> cache(capacity);
        for(auto key:trace) { hits+=cache.cached(key); cache.touch(key); }
    }
    else if(policy=="LIRS") {
        LIRS cache(capacity);
        for(auto key:trace) {
            bool hit=IS_VALID(cache.Peek(key));
            hits+=hit;
            if(hit) cache.Get(key); else cache.Add(key,0);
        }
    }
    else if(policy=="TinyLFU") {
        wtinylfu_cache<long long,bool> cache(capacity);
        for(auto key:trace) {
            hits+=cache.contains(key);
            cache.get_and_insert_if_missing(key,[](long long){return false;});
        }
    }
    else throw invalid_argument("unknown policy");
    double seconds=chrono::duration<double>(chrono::steady_clock::now()-start).count();
    cout<<setprecision(12)<<"{\"policy\":\""<<policy<<"\",\"capacity_objects\":"<<capacity
        <<",\"requests\":"<<trace.size()<<",\"hits\":"<<hits
        <<",\"hit_ratio\":"<<double(hits)/trace.size()<<",\"policy_cpu_seconds\":"<<seconds<<"}\n";
}
