// Record CacheSim's unchanged Sl readItem sequence, with no payload I/O.
// Windows subsequently performs every recorded byte range on owned files.
#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <sys/types.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
using namespace std;
#include "utils/globals.h"

struct Segment { int kind,count,step; ll key,slot; };
vector<Segment> events;
vector<ll> cache_signatures,observed_keys;
int recorded_cache=-1,recorded_disk=-1;
ll waiting_disk=-1;

void event(int kind,ll key,ll slot) {
    if(!events.empty()) {
        Segment& old=events.back();
        ll next_slot=old.slot+ll(old.count)*(old.step?old.step:1)*4096;
        int step=old.step;
        if(old.count==1) {
            if(slot==old.slot+4096)step=1;
            else if(slot==old.slot-4096)step=-1;
        }
        if(old.kind==kind && key==old.key+ll(old.count)*4096 && step
           && slot==old.slot+ll(old.count)*step*4096 && old.count<256) {
            old.step=step;++old.count;return;
        }
    }
    events.push_back({kind,1,0,key,slot});
}

ssize_t recorded_pread64(int fd,void* buffer,size_t bytes,off64_t offset) {
    if(bytes!=4096 || offset<0 || offset%4096)throw runtime_error("nonblock planned read");
    ll signature;
    if(fd==recorded_disk) {
        if(waiting_disk!=-1)throw runtime_error("unmatched backend read");
        signature=offset;waiting_disk=offset;
    } else if(fd==recorded_cache) {
        if(size_t(offset/4096)>=cache_signatures.size())throw runtime_error("cache read outside file");
        signature=cache_signatures[offset/4096];
        if(signature<0)throw runtime_error("read from an uninitialized cache slot");
        event(0,signature,offset);
    } else throw runtime_error("unowned planned descriptor");
    memcpy(buffer,&signature,sizeof(signature));observed_keys.push_back(signature);return bytes;
}

ssize_t recorded_pwrite64(int fd,const void* buffer,size_t bytes,off64_t offset) {
    if(fd!=recorded_cache || bytes!=4096 || offset<0 || offset%4096
       || size_t(offset/4096)>=cache_signatures.size())throw runtime_error("noncache planned write");
    ll signature;memcpy(&signature,buffer,sizeof(signature));
    if(waiting_disk!=signature)throw runtime_error("cache fill does not match backend read");
    cache_signatures[offset/4096]=signature;event(1,signature,offset);waiting_disk=-1;return bytes;
}

#define _RUN_HPP_INCLUDED_
#define pread64 recorded_pread64
#define pwrite64 recorded_pwrite64
#include "simulator/sl.h"
#include "simulator/fifoSl.h"
#include "simulator/lruSl.h"
#include "simulator/lfuSl.h"
#include "simulator/2qSl.h"
#include "simulator/tinylfuSl.h"
#include "cache/lirs.h"
#undef pread64
#undef pwrite64

void mkdir(string path) { filesystem::create_directories(path); }
string getSubstringAfter(const string& value,const string& part) {
    auto at=value.find(part);return at==string::npos?value:value.substr(at+part.size());
}
void checkFile(fstream& stream) { if(!stream)throw runtime_error("could not open owned input"); }
bool checkSpaceEnough(int fd,ll offset,ll size) {
    struct stat st;return fstat(fd,&st)==0 && S_ISREG(st.st_mode) && offset>=0 && size>0 && offset<=st.st_size-size;
}
bool checkRes(int value) { return value>=0; }
class SizedLirsSl:public Sl {
    LIRS cache_map{cache_size};
    bool isCached(const ll& key) override { return IS_VALID(cache_map.Peek(key)); }
    void accessKey(const ll& key,const bool& hit) override { if(hit)cache_map.Get(key);else cache_map.Add(key,0); }
    ll getVictim() override { return cache_map.getVictim(); }
};

template<class T> void binary(ofstream& file,T value) { file.write(reinterpret_cast<const char*>(&value),sizeof(value)); }
struct Request { ll start,blocks; };

template<class Policy> class Recorder:public Policy {
public:
    void run(const vector<Request>& requests,ll backend,const string& target) {
        recorded_cache=this->fd_cache;recorded_disk=this->fd_disk;
        cache_signatures.assign(cache_size,-1);io_on=true;
        ofstream file(target,ios::binary);if(!file)throw runtime_error("could not create plan");
        file.write("DGPLAN01",8);binary<int>(file,requests.size());binary<ll>(file,cache_size*4096);binary<ll>(file,backend);
        ll total=0,hits=0,segments=0;
        for(size_t i=0;i<requests.size();++i) {
            auto request=requests[i];vector<ll> keys;
            for(ll at=0;at<request.blocks;++at)keys.push_back(request.start+at*4096);
            events.clear();observed_keys.clear();waiting_disk=-1;
            ll before=this->st.read_hit_nums;
            auto begin=chrono::steady_clock::now();this->readItem(keys);
            ll elapsed=chrono::duration_cast<chrono::nanoseconds>(chrono::steady_clock::now()-begin).count();
            ll hit=this->st.read_hit_nums-before;
            if(waiting_disk!=-1 || ll(observed_keys.size())!=request.blocks)throw runtime_error("incomplete planned request");
            sort(observed_keys.begin(),observed_keys.end());
            for(ll j=0;j<request.blocks;++j)
                if(observed_keys[j]!=request.start+j*4096)throw runtime_error("planned reads differ from Size range");
            ll n=0,h=0;
            for(auto e:events){n+=e.count;if(e.kind==0)h+=e.count;}
            if(n!=request.blocks || h!=hit)throw runtime_error("coalesced counts changed policy result");
            binary<int>(file,i);binary<int>(file,events.size());binary<int>(file,request.blocks);binary<int>(file,hit);binary<ll>(file,elapsed);
            for(auto e:events) {
                binary<int>(file,e.kind);binary<int>(file,e.count);binary<ll>(file,e.key);
                binary<ll>(file,e.slot);binary<int>(file,e.step?e.step:1);
            }
            total+=request.blocks;hits+=hit;segments+=events.size();
        }
        file.close();if(!file)throw runtime_error("short plan write");
        cout<<"PLAN_OK requests="<<requests.size()<<" blocks="<<total<<" hit_blocks="<<hits<<" segments="<<segments<<'\n';
    }
};

int main(int argc,char** argv) {
    try {
        if(argc!=8)throw invalid_argument("usage: cache_block_plan ranges.txt dummy_cache dummy_backend_directory policy capacity_blocks backend_bytes output.plan");
        block_size=4096;cache_size=stoull(argv[5]);ll backend=stoll(argv[6]);
        if(cache_size<10 || cache_size>2000000 || backend<4096 || backend>64LL*1024*1024*1024 || backend%4096)
            throw invalid_argument("plan exceeds bounded cache/backend size");
        cache_path=argv[2];storage_dir=string(argv[3])+"/";
        for(string name:{cache_path,storage_dir+"disk.bin"})
            if(filesystem::is_symlink(name) || !filesystem::is_regular_file(name)
               || !filesystem::is_regular_file(filesystem::path(name).parent_path()/".diffgen-owned"))
                throw invalid_argument("owned sparse planning files required");
        vector<Request> requests;ifstream input(argv[1]);Request r;ll total=0;
        while(input>>r.start>>r.blocks) {
            if(r.start<0 || r.start%4096 || r.blocks<0 || r.blocks>65536
               || (r.blocks && r.start+r.blocks*4096>backend))throw invalid_argument("invalid aligned Size range");
            requests.push_back(r);total+=r.blocks;
            if(requests.size()>10000 || total>100000000)throw invalid_argument("plan exceeds 10k records / 100M block budget");
        }
        if(requests.empty())throw invalid_argument("empty plan");
        string policy=argv[4];io_on=true;
        if(policy=="FIFO")Recorder<FifoSl>().run(requests,backend,argv[7]);
        else if(policy=="LRU")Recorder<LruSl>().run(requests,backend,argv[7]);
        else if(policy=="LFU")Recorder<LfuSl>().run(requests,backend,argv[7]);
        else if(policy=="2Q")Recorder<TqSl>().run(requests,backend,argv[7]);
        else if(policy=="LIRS")Recorder<SizedLirsSl>().run(requests,backend,argv[7]);
        else if(policy=="TinyLFU")Recorder<TinylfuSl>().run(requests,backend,argv[7]);
        else throw invalid_argument("unknown policy");
    } catch(const exception& e) { cerr<<e.what()<<'\n';return 1; }
}
