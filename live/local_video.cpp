// Shared by the standalone benchmark and NX-local monitoring mode.
#define NX_LIVE_LIBRARY
#include "../native.cpp"

namespace {
struct Video {
    VideoCapture cap[2];
    unique_ptr<Input> input[2];
    bool dual;
    int cur=0;
    bool pending=false;

    explicit Video(const char* left,const char* right):dual(right!=nullptr){
        gst_init(nullptr,nullptr);
        for(int i=0;i<(dual?2:1);i++){
            require(cap[i].open(decoderPipe(i?right:left,false,true),CAP_GSTREAMER),"NVDEC open failed");
        }
        auto& d=*live::detector;
        for(auto& s:d.slots)fill_n(s.in,d.width*d.height*3,114.f/255.f);
    }

    bool submit(int slot,int stream){
        auto& d=*live::detector;
        auto& s=d.slots[slot];
        if(!cap[stream].read(s.image))return false;
        auto& im=s.image;
        auto& cfg=input[slot];
        if(!cfg)cfg=make_unique<Input>(d.width,d.height,im.cols,im.rows*2/3);
        require(im.type()==CV_8UC1 && cfg->ow==im.cols && cfg->oh*3==im.rows*2 &&
                cfg->ow%2==0 && cfg->oh%2==0 && cfg->anchors.size()==size_t(d.count),"Unexpected NV12 layout");
        cfg->prepare(im,s.in);
        gpu(cudaEventRecord(s.begin,d.stream));
        gpu(cudaGraphLaunch(s.graph,d.stream));
        gpu(cudaEventRecord(s.done,d.stream));
        return true;
    }

    bool next(float* out){
        auto& d=*live::detector;
        if(dual){
            bool v=submit(0,0),i=submit(1,1);
            require(v==i,"Dual videos ended on different frames");
            if(!v)return false;
            d.collect(0,*input[0],out);
            d.collect(1,*input[1],out+322);
        }else{
            // As in the native CLI, overlap the next read/submit with current inference.
            if(!pending && !submit(cur,0))return false;
            pending=submit(1-cur,0);
            d.collect(cur,*input[cur],out);
            out[322]=out[323]=0.f;
            cur=1-cur;
        }
        return true;
    }
};
unique_ptr<Video> video;
}

extern "C" int local_open(const char* a,const char* b)try{
    video=make_unique<Video>(a,b);
    return 0;
}catch(const exception& e){cerr<<e.what()<<endl;return -1;}
extern "C" int local_next(float* out)try{
    return video->next(out)?1:0;
}catch(const exception& e){cerr<<e.what()<<endl;return -1;}
extern "C" void local_close(){
    cudaStreamSynchronize(live::detector->stream);
    video.reset();
}
