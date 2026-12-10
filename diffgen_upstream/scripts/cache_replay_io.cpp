// File-backed measured reads using CacheSim's original policy and I/O headers.
// The original run.h launcher is excluded: this adapter owns all paths/limits.
#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;
#define _RUN_HPP_INCLUDED_
#include "simulator/sl.h"
#include "simulator/fifoSl.h"
#include "simulator/lruSl.h"
#include "simulator/lfuSl.h"
#include "simulator/2qSl.h"
#include "simulator/tinylfuSl.h"
#include "cache/lirs.h"

void mkdir(string path) { filesystem::create_directories(path); }
string getSubstringAfter(const string& value,const string& part) {
    auto at=value.find(part);return at==string::npos?value:value.substr(at+part.size());
}
void checkFile(fstream& stream) {
    if(!stream)throw runtime_error("could not open owned input file");
}
bool checkSpaceEnough(int fd,ll offset,ll size) {
    struct stat info;
    return fstat(fd,&info)==0 && S_ISREG(info.st_mode) && offset>=0 && size>0 && offset<=info.st_size-size;
}
bool checkRes(int result) { return result>=0; }

// Upstream LirsSl default-constructs LIRS (capacity 1000). Bind the actual
// configured capacity here; the LIRS algorithm header remains unchanged.
class SizedLirsSl:public Sl {
    LIRS cache_map{cache_size};
    bool isCached(const ll& key) override { return IS_VALID(cache_map.Peek(key)); }
    void accessKey(const ll& key,const bool& get) override {
        if(get)cache_map.Get(key);else cache_map.Add(key,0);
    }
    ll getVictim() override { return cache_map.getVictim(); }
};

template<class Policy> class Measured:public Policy {
public:
    void chunk(const vector<ll>& keys,size_t first,size_t last,const string& output) {
        // Rebuild the exact deterministic policy state for this prefix.
        // Cache contents are restored outside the measured request interval,
        // allowing a bounded worker to resume after an interrupted chunk.
        io_on=false;
        for(size_t i=0;i<first;++i) { vector<ll> one{keys[i]};this->readItem(one); }
        vector<bool> used(cache_size,false);
        size_t restored=0;
        for(const auto& item:this->block_map) {
            ll slot=item.second.offset_cache;
            if(slot<0)continue;
            if(slot%block_size || slot/block_size>=ll(cache_size) || used[slot/block_size])
                throw runtime_error("invalid physical-cache slot reconstruction");
            used[slot/block_size]=true;
            memset(this->buffer_write,0,block_size);
            memcpy(this->buffer_write,&item.first,sizeof(ll));
            if(pwrite(this->fd_cache,this->buffer_write,block_size,slot)!=block_size)
                throw runtime_error("cache restoration write failed");
            ++restored;
        }
        if(fsync(this->fd_cache))throw runtime_error("cache restoration fsync failed");
        io_on=true;
        vector<ll> ns;
        vector<bool> hits;
        for(size_t i=first;i<last;++i) {
            vector<ll> one{keys[i]};
            auto begin=chrono::steady_clock::now();
            bool hit=this->readItem(one);
            auto elapsed=chrono::duration_cast<chrono::nanoseconds>(chrono::steady_clock::now()-begin).count();
            ll signature;
            memcpy(&signature,this->buffer_read,sizeof(ll));
            if(signature!=keys[i])throw runtime_error("read data does not match the requested block");
            hits.push_back(hit);ns.push_back(elapsed);
        }
        ofstream file(output);
        if(!file)throw runtime_error("could not write chunk results");
        file<<"request,hit,latency_ns\n";
        for(size_t i=0;i<ns.size();++i)file<<first+i<<','<<hits[i]<<','<<ns[i]<<'\n';
        file.close();
        cout<<"CHUNK_OK requests="<<ns.size()<<" restored_cache_blocks="<<restored<<'\n';
    }
};

void require_owned_file(const string& path) {
    if(filesystem::is_symlink(path) || !filesystem::is_regular_file(path))
        throw runtime_error("only existing regular files are allowed");
    if(!filesystem::is_regular_file(filesystem::path(path).parent_path()/".diffgen-owned"))
        throw runtime_error("file is outside a marked experiment directory");
}

int main(int argc,char** argv) {
    try {
        if(argc!=9)throw invalid_argument("usage: cache_replay_io offsets.txt cache.bin backend_directory policy capacity first last output.csv");
        const string offsets=argv[1], backend=argv[3],policy=argv[4],output=argv[8];
        cache_path=argv[2];storage_dir=backend+"/";cache_size=stoull(argv[5]);
        size_t first=stoull(argv[6]),last=stoull(argv[7]);
        block_size=4096;
        if(cache_size<10 || cache_size>10000 || last<first || last-first>10000)
            throw invalid_argument("worker exceeds capacity or 10000-request bound");
        require_owned_file(cache_path);require_owned_file(storage_dir+"disk.bin");
        if(filesystem::file_size(cache_path)!=cache_size*block_size)
            throw invalid_argument("cache file size does not match configured capacity");
        vector<ll> keys;
        ifstream source(offsets);ll key;
        while(source>>key) {
            if(key<0 || key%block_size)throw invalid_argument("invalid compact block offset");
            keys.push_back(key);
            if(keys.size()>10000)throw invalid_argument("trace exceeds 10000 requests");
        }
        if(keys.empty() || last>keys.size())throw invalid_argument("invalid input/range");
        disk_size=filesystem::file_size(storage_dir+"disk.bin")/block_size;
        for(ll k:keys)if(k/block_size>=disk_size)throw invalid_argument("block outside owned backend file");
        trace_size=keys.size();io_on=false;
        if(policy=="FIFO")Measured<FifoSl>().chunk(keys,first,last,output);
        else if(policy=="LRU")Measured<LruSl>().chunk(keys,first,last,output);
        else if(policy=="LFU")Measured<LfuSl>().chunk(keys,first,last,output);
        else if(policy=="2Q")Measured<TqSl>().chunk(keys,first,last,output);
        else if(policy=="LIRS")Measured<SizedLirsSl>().chunk(keys,first,last,output);
        else if(policy=="TinyLFU")Measured<TinylfuSl>().chunk(keys,first,last,output);
        else throw invalid_argument("unknown policy");
        return 0;
    } catch(const exception& error) { cerr<<error.what()<<'\n';return 1; }
}
