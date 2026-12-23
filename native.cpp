// Jetson Xavier NX, TensorRT 8.5. Run on the ir454 course model, one frame per inference.
#include <NvInfer.h>
#include <cuda_runtime_api.h>
#include <opencv2/opencv.hpp>
#include <gst/app/gstappsrc.h>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <memory>
#include <set>
#include <stdexcept>
#include <sstream>
#include <filesystem>
#include <mutex>
#include <condition_variable>
#include <thread>
#include <numeric>
#include <algorithm>
using namespace std;
using namespace cv;
using namespace nvinfer1;
namespace fs=std::filesystem;
using Clock=chrono::steady_clock;
static double elapsed(Clock::time_point t){return chrono::duration<double>(Clock::now()-t).count();}
static void require(bool ok,string msg){ if(!ok) throw runtime_error(msg); }
static void gpu(cudaError_t code){require(code==cudaSuccess,cudaGetErrorString(code));}
struct Log:ILogger{
 void log(Severity level,const char* s) noexcept override {
    if(level<=Severity::kWARNING) cerr<<s<<endl;
 }
} logger;

static string decoderPipe(const string& src,bool paced,bool fast){
    auto escaped=g_strescape(fs::absolute(src).c_str(),nullptr);
    string pipe="filesrc location=\""+string(escaped)+"\" ! qtdemux ! h264parse ! ";
    g_free(escaped);
    if(paced)pipe+="identity sync=true ! ";
    pipe+="nvv4l2decoder ";
    if(fast)pipe+="enable-max-performance=true ";
    return pipe+"! nvvidconv ! video/x-raw,format=NV12 ! appsink sync=false drop=false max-buffers=4";
}

// Return NV12 storage only after appsrc and downstream elements release the buffer.
struct FramePool {
    mutex lock;
    vector<Mat> spare;
    FramePool(){spare.reserve(8);}
    void take(Mat& dst){
        if(!dst.empty())return;
        lock_guard<mutex> guard(lock);
        if(spare.empty())return;
        dst=std::move(spare.back());spare.pop_back();
    }
    struct Owned {shared_ptr<FramePool> pool;Mat image;};
    static void release(gpointer p){
        unique_ptr<Owned> item(static_cast<Owned*>(p));
        auto& pool=*item->pool;
        lock_guard<mutex> guard(pool.lock);
        if(pool.spare.size()<8)pool.spare.push_back(std::move(item->image));
    }
};

struct Encoder {
 GstElement *pipe=nullptr, *src=nullptr;
 double fps=0;
 int64_t count=0;
 shared_ptr<FramePool> pool=make_shared<FramePool>();
 bool fast=true;
 void open(string filename,int w,int h,double hz,bool optimized=true) {
    require(!fs::exists(filename),"Output exists. Pick a new filename.");
    fast=optimized;
    fps=hz;
    GError *err=nullptr;
    string spec="appsrc name=feed format=time is-live=false block=true ! queue max-size-buffers=4 ! nvvidconv ! video/x-raw(memory:NVMM),format=NV12 ! nvv4l2h264enc bitrate=8000000 iframeinterval=30 ";
    if(fast)spec+="maxperf-enable=true ";
    spec+="! h264parse ! qtmux ! filesink name=target sync=false";
    pipe=gst_parse_launch(spec.c_str(),&err);
    if(err)throw runtime_error(err->message);
    require(pipe,"encoder pipeline failed");
    src=gst_bin_get_by_name(GST_BIN(pipe),"feed");
    auto sink=gst_bin_get_by_name(GST_BIN(pipe),"target");
    g_object_set(sink,"location",filename.c_str(),nullptr);
    gst_object_unref(sink);
    int n,d; gst_util_double_to_fraction(fps,&n,&d);
    auto caps=gst_caps_new_simple("video/x-raw","format",G_TYPE_STRING,"NV12","width",G_TYPE_INT,w,"height",G_TYPE_INT,h,"framerate",GST_TYPE_FRACTION,n,d,nullptr);
    gst_app_src_set_caps(GST_APP_SRC(src),caps);
    gst_caps_unref(caps);
    require(gst_element_set_state(pipe,GST_STATE_PLAYING)!=GST_STATE_CHANGE_FAILURE,"encoder start failed");
 }
 void push(Mat& frame){
    require(frame.isContinuous() && frame.type()==CV_8UC1,"unexpected NV12 frame stride");
    GstBuffer* b=nullptr;
    if(fast){
        auto holder=make_unique<FramePool::Owned>(FramePool::Owned{pool,std::move(frame)});
        auto& image=holder->image;
        b=gst_buffer_new_wrapped_full(GST_MEMORY_FLAG_READONLY,image.data,image.total(),0,
                                      image.total(),holder.get(),FramePool::release);
        require(b!=nullptr,"Cannot wrap NV12 frame");
        holder.release();
    }else{
        b=gst_buffer_new_allocate(nullptr,frame.total(),nullptr);
        require(b!=nullptr,"Cannot allocate NV12 frame");
        gst_buffer_fill(b,0,frame.data,frame.total());
    }
    GST_BUFFER_PTS(b)=llround(count*double(GST_SECOND)/fps);
    GST_BUFFER_DURATION(b)=llround((count+1)*double(GST_SECOND)/fps)-GST_BUFFER_PTS(b);
    require(gst_app_src_push_buffer(GST_APP_SRC(src),b)==GST_FLOW_OK,"video encode failed");
    count++;
 }
 void finish(){
    if(!pipe)return;
    gst_app_src_end_of_stream(GST_APP_SRC(src));
    auto bus=gst_element_get_bus(pipe);
    auto msg=gst_bus_timed_pop_filtered(bus,20*GST_SECOND,GstMessageType(GST_MESSAGE_EOS|GST_MESSAGE_ERROR));
    require(msg && GST_MESSAGE_TYPE(msg)==GST_MESSAGE_EOS,"output not finalized");
    gst_message_unref(msg);gst_object_unref(bus);
 }
 ~Encoder(){
    if(pipe)gst_element_set_state(pipe,GST_STATE_NULL);
    if(src)gst_object_unref(src);
    if(pipe)gst_object_unref(pipe);
 }
};

#include "tracking.hpp"
#include "frame_plan.hpp"
struct Anchor {float x,y,s;};
struct Input {
    int w,h,rw,rh,padX,padY,ow,oh;
    float scale;
    vector<Anchor> anchors;
    Input(int w,int h,int ow,int oh): w(w),h(h),ow(ow),oh(oh) {
        scale=min(float(w)/ow,float(h)/oh);
        rw=2*lround(ow*scale/2);rh=2*lround(oh*scale/2);
        padX=(w-rw)/2;padY=(h-rh)/2;
        for(int s:{8,16,32})for(int j=0;j<h/s;j++)for(int i=0;i<w/s;i++)
            anchors.push_back({(i+.5f)*s,(j+.5f)*s,float(s)});
    }
    Mat smallY,smallUV,rgb;
    void prepare(const Mat &im,float* blob){
        Mat y(oh,ow,CV_8U,im.data,im.step),uv(oh/2,ow/2,CV_8UC2,im.data+im.step*oh,im.step);
        resize(y,smallY,Size(rw,rh));
        resize(uv,smallUV,Size(rw/2,rh/2));
        cvtColorTwoPlane(smallY,smallUV,rgb,COLOR_YUV2RGB_NV12);
        // Padding stays fixed between frames.
        for(int j=0;j<rh;j++){
            const uchar* p=rgb.ptr(j);
            float* d=blob+(j+padY)*w+padX;
            for(int i=0;i<rw;i++){
                d[i]=p[3*i]*(1.f/255); d[i+w*h]=p[3*i+1]*(1.f/255); d[i+w*h*2]=p[3*i+2]*(1.f/255);
            }
        }
    }
    vector<Box> decode(const float* raw){
        vector<Box> proposals,keep;
        int n=anchors.size();
        for(int i=0;i<n;i++){
            float score=raw[4*n+i];
            if(!isfinite(score) || score<.10f) continue;
            auto a=anchors[i];
            float x=(a.x-a.s*raw[i]-padX)/scale, y=(a.y-a.s*raw[n+i]-padY)/scale;
            float r=(a.x+a.s*raw[2*n+i]-padX)/scale,b=(a.y+a.s*raw[3*n+i]-padY)/scale;
            if(r>x && b>y) proposals.push_back({{x,y,r-x,b-y},score});
        }
        sort(proposals.begin(),proposals.end(),[](const Box& a,const Box& b){return a.score>b.score;});
        for(auto b:proposals){
            bool ok=true;
            for(const auto& k:keep) if(drone::overlap(k.r,b.r)>.7f){ok=false;break;}
            if(ok)keep.push_back(b);
        }
        for(auto& b:keep)b.r=b.r & Rect2f(0,0,ow,oh);
        keep.erase(remove_if(keep.begin(),keep.end(),[](const Box& b){return b.r.area()<=0;}),keep.end());
        return keep;
    }
};

struct Slot {
    Mat image;
    Clock::time_point readStart;
    float *in=nullptr,*out=nullptr;
    cudaGraphExec_t graph=nullptr;
    cudaEvent_t begin=nullptr,done=nullptr;
    ~Slot(){
        if(graph)cudaGraphExecDestroy(graph);
        if(begin)cudaEventDestroy(begin);
        if(done)cudaEventDestroy(done);
        if(in)cudaFreeHost(in);
        if(out)cudaFreeHost(out);
    }
};
static mutex initLock,stepLock,printLock;
static condition_variable paired;
static int arrived=0, pairPhase=0, position=-1;
static bool dual=false;
static Clock::time_point sharedStart;
static void meet(int index){
    unique_lock<mutex> lock(stepLock);
    int old=pairPhase;
    if(arrived==0)position=index;
    require(index==position,"source frames out of sync");
    if(++arrived==2){
        arrived=0;
        if(index==-1)sharedStart=Clock::now();
        ++pairPhase;
        lock.unlock();paired.notify_all();
    }else{
        require(paired.wait_for(lock,chrono::seconds(90),[&]{return pairPhase!=old;}),"second stream timed out");
    }
}

int worker(int argc,char**argv,int channel)try {
    unique_lock<mutex> init(initLock);
    require(argc>=3,"usage: ./nx_native model.engine input.mp4 [--save output.mp4] [--csv boxes.csv] [--expect N] [--single|--multi] [--stable] [--tiles [--tile-pipeline]] [--mapped] [--paced] [--legacy-io]");
    string engine=argv[1],src=argv[2],save,table;
    bool barrier=false; bool paced=false;
    bool single=false,multi=false,fast=true,tiles=false,mapped=false;
    bool stable=false,pipeline=false;
    std::set<int> emitted;
    int expected=0;
    for(int i=3;i<argc;i++){
        string arg=argv[i];
        if(arg=="--barrier"){ barrier=true; continue; }
        if(arg=="--paced"){ paced=true; continue; }
        if(arg=="--single"){ single=true; continue; }
        if(arg=="--multi"){ multi=true; continue; }
        if(arg=="--tiles"){ tiles=true; continue; }
        if(arg=="--stable"){ stable=true; continue; }
        if(arg=="--tile-pipeline"){ pipeline=true; continue; }
        if(arg=="--mapped"){ mapped=true; continue; }
        if(arg=="--legacy-io"){fast=false;continue;}
        require(i+1<argc,"Missing argument");
        if(arg=="--save")save=argv[++i];
        else if(arg=="--csv")table=argv[++i];
        else if(arg=="--expect")expected=stoi(argv[++i]);
        else throw runtime_error("Invalid argument "+arg);
    }
    require(!(single&&(multi||tiles)),"Choose either --single or --multi [--tiles]");
    require(!pipeline || tiles,"--tile-pipeline requires --tiles");
    const drone::FramePlan plan{tiles,pipeline};
    require(fs::is_regular_file(src),"Input video missing");

    ifstream f(engine,ios::binary);
    require(f.good(),"Cannot open engine");
    vector<char> data((istreambuf_iterator<char>(f)),{});
    unique_ptr<IRuntime> runtime(createInferRuntime(logger));
    require(bool(runtime),"No TensorRT runtime");
    unique_ptr<ICudaEngine> e(runtime->deserializeCudaEngine(data.data(),data.size()));
    require(e && e->getNbBindings()==2,"Invalid engine. Rebuild on this board.");
    unique_ptr<IExecutionContext> ctx(e->createExecutionContext());
    require(bool(ctx),"Failed to create context");
    int a=e->getBindingIndex("images"),b=e->getBindingIndex("output0");
    require(a>=0 && b>=0 && e->getBindingDataType(a)==nvinfer1::DataType::kFLOAT && e->getBindingDataType(b)==nvinfer1::DataType::kFLOAT,"Invalid bindings");
    auto id=e->getBindingDimensions(a),od=e->getBindingDimensions(b);
    require(id.nbDims==4 && od.nbDims==3 && od.d[2]>0,"Invalid tensor dimensions");
    int w=id.d[3],h=id.d[2],n=od.d[2];
    require(id.nbDims==4 && id.d[0]==1 && id.d[1]==3 && w>0 && h>0 && od.nbDims==3 && od.d[0]==1 && od.d[1]==5,"Wrong tensor shapes");
    size_t ib=w*h*3*sizeof(float),ob=n*5*sizeof(float);
    cudaStream_t stream;
    gpu(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    void *buf[2]{};
    if(mapped){
        int device;
        cudaDeviceProp prop{};
        gpu(cudaGetDevice(&device));
        gpu(cudaGetDeviceProperties(&prop,device));
        require(prop.integrated && prop.canMapHostMemory,"--mapped needs an integrated GPU with mapped host memory");
    }else{
        gpu(cudaMalloc(&buf[a],ib));gpu(cudaMalloc(&buf[b],ob));
    }
    Slot slots[3];
    for(int index=0;index<plan.count();++index){
        auto& s=slots[index];
        unsigned flags=mapped ? cudaHostAllocMapped : cudaHostAllocDefault;
        gpu(cudaHostAlloc(reinterpret_cast<void**>(&s.in),ib,flags));
        gpu(cudaHostAlloc(reinterpret_cast<void**>(&s.out),ob,flags));
        if(mapped){
            // Capture slot-specific addresses. The completion event fences CPU access.
            gpu(cudaHostGetDevicePointer(&buf[a],s.in,0));
            gpu(cudaHostGetDevicePointer(&buf[b],s.out,0));
        }
        fill_n(s.in,w*h*3,114.f/255);
        gpu(cudaEventCreate(&s.begin));
        gpu(cudaEventCreateWithFlags(&s.done,cudaEventBlockingSync));
        auto enqueue=[&](){
            if(!mapped)gpu(cudaMemcpyAsync(buf[a],s.in,ib,cudaMemcpyHostToDevice,stream));
            require(ctx->enqueueV2(buf,stream,nullptr),"enqueue failed");
            if(!mapped)gpu(cudaMemcpyAsync(s.out,buf[b],ob,cudaMemcpyDeviceToHost,stream));
        };
        enqueue();gpu(cudaStreamSynchronize(stream));
        cudaGraph_t graph;
        gpu(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        enqueue();gpu(cudaStreamEndCapture(stream,&graph));
        gpu(cudaGraphInstantiate(&s.graph,graph,nullptr,nullptr,0));
        gpu(cudaGraphDestroy(graph));
    }
    for(int k=0;k<30;k++)gpu(cudaGraphLaunch(slots[0].graph,stream));
    gpu(cudaStreamSynchronize(stream));
    ofstream csv;
    if(!table.empty()){
        require(!fs::exists(table),"CSV already exists");
        csv.open(table);require(csv.good(),"Cannot open CSV");
        csv<<"frame,track,x,y,width,height,confidence\n";
    }
    cout<<"GPU ready "<<w<<"x"<<h<<" batch=1, tracking=two-pass-Kalman, save="<<!save.empty()<<endl;
    init.unlock();
    auto syncPair=[&](int index){
        if(dual){meet(index);return;}
        if(!barrier)return;
        cout<<"BARRIER "<<index<<endl;
        char ack;
        require(bool(cin.get(ack)) && ack=='g',"pair supervisor stopped");
    };
    syncPair(-1);
    auto start=dual ? sharedStart : Clock::now();
    VideoCapture cap(decoderPipe(src,paced,fast), CAP_GSTREAMER);
    require(cap.isOpened(),"Expected H.264 MP4 with NVIDIA GStreamer plugins");
    auto fps=cap.get(CAP_PROP_FPS);
    int ow=0,oh=0,tileWidth=0,frames=0,processed=0,hits=0,boxes=0;
    double waitTime=0,prepTime=0,decodeTime=0,postTime=0;
    vector<double> completed,graphMs,latencyMs;
    size_t peak=0,multiFrames=0;
    completed.reserve(expected>0 ? expected : 1000);
    Encoder encoder;
    unique_ptr<Input> input;
    drone::TwoPass tracker;
    drone::SingleTarget focus;
    if(stable)tracker.enableStability(isfinite(fps) && fps>0 ? fps : 20.);
    auto finish=[&](int frame){
        require(frame==processed,"Frame pipeline lost ordering");
        auto& s=slots[plan.left(frame)];
        auto& last=slots[plan.right(frame)];
        auto t=Clock::now();
        // Both tiles are queued on the same stream, so the last fence covers both.
        gpu(cudaEventSynchronize(last.done));
        waitTime+=elapsed(t);
        t=Clock::now();
        float duration;
        gpu(cudaEventElapsedTime(&duration,s.begin,s.done));
        if(tiles){
            float rightMs;
            gpu(cudaEventElapsedTime(&rightMs,last.begin,last.done));
            duration+=rightMs;
        }
        graphMs.push_back(duration);
        auto found=input->decode(s.out);
        if(tiles){
            auto right=input->decode(last.out);
            for(auto& b:right)b.r.x+=ow-tileWidth;
            // Each half owns its central area. The overlap supplies context at the seam.
            const float mid=ow*.5f;
            found.erase(remove_if(found.begin(),found.end(),[&](const Box& b){
                return b.r.x+b.r.width*.5f>=mid;
            }),found.end());
            const size_t leftCount=found.size();
            for(auto& b:right){
                if(b.r.x+b.r.width*.5f<mid)continue;
                auto end=found.begin()+leftCount;
                auto duplicate=find_if(found.begin(),end,[&](const Box& a){return drone::overlap(a.r,b.r)>.50f;});
                if(duplicate==end)found.push_back(b);
                else if(duplicate->score<b.score)*duplicate=b;
            }
        }
        tracker.update(found,processed);
        // Optional single-target display. Preserve internal multi-target state.
        if(single && stable)focus.select(found,processed,tracker.maxGap);
        else if(single && found.size()>1){
            Box top=*max_element(found.begin(),found.end(),[](const Box &a,const Box &b){return a.score<b.score;});
            found.assign(1,top);
        }
        for(const auto& obj:found) emitted.insert(obj.id);
        peak=max(peak,found.size());
        multiFrames+=(found.size()>=2);
        hits+=!found.empty();boxes+=found.size();
        Mat y(oh,ow,CV_8U,s.image.data,s.image.step);
        for(auto &obj:found){
            Rect rect=obj.r;
            if(csv.is_open())csv<<processed<<","<<obj.id<<","<<obj.r.x<<","<<obj.r.y<<","<<obj.r.width<<","<<obj.r.height<<","<<obj.score<<"\n";
            if(!save.empty()){
                string text="drone #"+to_string(obj.id)+" "+to_string(int(obj.score*100))+"%";
                Point pos(min(max(0,rect.x),max(0,ow-190)),max(20,rect.y-6));
                rectangle(y,rect,Scalar(16),4);
                rectangle(y,rect,Scalar(235),2);
                putText(y,text,pos,FONT_HERSHEY_SIMPLEX,.57,Scalar(16),4);
                putText(y,text,pos,FONT_HERSHEY_SIMPLEX,.57,Scalar(235),1);
            }
        }
        if(!save.empty())encoder.push(s.image);
        latencyMs.push_back(elapsed(s.readStart)*1000);
        completed.push_back(elapsed(start));
        processed++;
        postTime+=elapsed(t);
        syncPair(processed);
        if(channel==0 && processed%250==0)cout<<"processed="<<processed<<" fps="<<processed/elapsed(start)<<endl;
    };
    for(;;){
        auto& s=slots[plan.left(frames)];
        auto t=Clock::now();
        s.readStart=t;
        if(fast && !save.empty())encoder.pool->take(s.image);
        if(!cap.read(s.image))break;
        decodeTime+=elapsed(t);
        if(frames==0){
            ow=s.image.cols;oh=s.image.rows*2/3;
            tileWidth=tiles ? ((ow/2+ow/20+1)&~1) : ow;
            require(tileWidth>0 && tileWidth<=ow && ow%2==0 && oh%2==0,"Invalid NV12 crop");
            input.reset(new Input(w,h,tileWidth,oh));
            require(int(input->anchors.size())==n,"Wrong grid");
            if(!save.empty()){
                require(fps>0 && isfinite(fps),"Invalid source FPS");
                encoder.open(save,ow,oh,fps,fast);
            }
        }
        require(s.image.type()==CV_8UC1 && s.image.cols==ow && s.image.rows==oh*3/2,"Invalid NV12 frame");
        plan.push(frames,[&](int index,int k){
            const auto prepStart=Clock::now();
            Slot& job=slots[index];
            int x=k ? ow-tileWidth : 0;
            // An even horizontal offset preserves UV alignment and the full source pitch.
            input->prepare(s.image.colRange(x,x+tileWidth),job.in);
            gpu(cudaEventRecord(job.begin,stream));
            gpu(cudaGraphLaunch(job.graph,stream));
            gpu(cudaEventRecord(job.done,stream));
            prepTime+=elapsed(prepStart);
        },finish);
        frames++;
    }
    require(frames>0,"No frames decoded");
    plan.drain(frames,finish);
    encoder.finish();
    cap.release();
    if(csv.is_open()){csv.close();require(csv.good(),"CSV write failed");}
    double seconds=elapsed(start);
    require(frames==processed && (!expected || expected==processed),"Frame count mismatch");
    lock_guard<mutex> output(printLock);
    if(completed.size()>2) {
        size_t lo=min(completed.size()/5,size_t(100)), hi=completed.size()-1;
        cout<<fixed<<setprecision(4)<<"TIMING paced="<<paced<<" first_s="<<completed.front()
            <<" last_s="<<completed.back()<<" warm_frames="<<lo
            <<" steady_fps="<<(hi-lo)/(completed[hi]-completed[lo])<<endl;
        if(!table.empty()){
            string times=table+".time.csv";
            require(!fs::exists(times),"Timing log exists");
            ofstream timing(times);
            timing<<"frame,submitted_to_encoder_s,graph_ms,read_to_submit_ms\n"<<fixed<<setprecision(6);
            for(size_t i=0;i<completed.size();++i) timing<<i<<","<<completed[i]<<","<<graphMs[i]<<","<<latencyMs[i]<<"\n";
            timing.close(); require(timing.good(),"Failed to write timings");
        }
    }
    sort(latencyMs.begin(),latencyMs.end());
    cout<<fixed<<setprecision(3)<<"RESULT channel="<<channel<<" frames="<<processed<<" source="<<ow<<"x"<<oh<<" input="<<w<<"x"<<h<<" video_fps="<<fps
        <<" peak_tracks="<<peak<<" multi_frames="<<multiFrames<<" fast_io="<<fast<<" tiles="<<(tiles?2:1)<<" mapped="<<mapped
        <<" stable="<<stable<<" tile_pipeline="<<pipeline<<" duplicates="<<tracker.duplicates<<" rejected_large="<<focus.rejected
        <<" graph_ms="<<accumulate(graphMs.begin(),graphMs.end(),0.)/frames
        <<" read_submit_ms="<<accumulate(latencyMs.begin(),latencyMs.end(),0.)/frames
        <<" read_submit_p95_ms="<<latencyMs[size_t(ceil(.95*frames))-1]
        <<" frames_with_boxes="<<hits<<" boxes="<<boxes<<" ids="<<emitted.size()<<" single="<<single<<" internal_ids="<<tracker.next-1<<" weak_matches="<<tracker.weakMatches<<" restored="<<tracker.restored<<" seconds="<<seconds<<" fps="<<processed/seconds
        <<" read_ms="<<decodeTime*1000/frames<<" prep_submit_ms="<<prepTime*1000/frames
        <<" gpu_wait_ms="<<waitTime*1000/frames<<" post_write_ms="<<postTime*1000/frames<<endl;
    if(!mapped){gpu(cudaFree(buf[a]));gpu(cudaFree(buf[b]));}
    gpu(cudaStreamDestroy(stream));
    return 0;
} catch(const exception& ex){cerr<<"ERROR "<<ex.what()<<endl;if(dual)std::_Exit(1);return 1;}

#ifdef NX_LIVE_LIBRARY
#include "live/engine.hpp"
#else
#include "codec_bench.hpp"

int main(int argc,char**argv){
    for(int i=1;i<argc;++i)if(string(argv[i])=="--mapped"){
        auto status=cudaSetDeviceFlags(cudaDeviceMapHost);
        if(status!=cudaSuccess){cerr<<cudaGetErrorString(status)<<endl;return 1;}
        break;
    }
    cv::setNumThreads(1);
    gst_init(nullptr,nullptr);
    if(argc>1 && string(argv[1])=="--codec")return codecBench(argc,argv);
    for(int i=1;i<argc;i++){
        if(string(argv[i])!="--pair")continue;
        dual=true;
        thread right([&]{worker(argc-i,argv+i,1);});
        worker(i,argv,0);
        right.join();
        return 0;
    }
    return worker(argc,argv,0);
}
#endif
