// Included only by the NX_LIVE_LIBRARY build of native.cpp.
// The original CLI and this backend share Input::decode, Slot and TensorRT logging.
namespace live {
struct Detector {
    unique_ptr<IRuntime> runtime;
    unique_ptr<ICudaEngine> engine;
    unique_ptr<IExecutionContext> context;
    cudaStream_t stream{};
    Slot slots[2];
    int width=0,height=0,count=0;
    vector<uchar> jpeg;
    double decodeMs=0;

    void load(const char* name){
        cv::setNumThreads(1);
        gpu(cudaSetDeviceFlags(cudaDeviceMapHost));
        ifstream in(name,ios::binary);
        require(in.good(),"Cannot read FP16 engine");
        vector<char> file((istreambuf_iterator<char>(in)),{});
        runtime.reset(createInferRuntime(logger));
        require(bool(runtime),"TensorRT runtime missing");
        engine.reset(runtime->deserializeCudaEngine(file.data(),file.size()));
        require(engine && engine->getNbBindings()==2,"Invalid TensorRT engine");
        int a=engine->getBindingIndex("images"), b=engine->getBindingIndex("output0");
        require(a>=0 && b>=0 && engine->getBindingDataType(a)==nvinfer1::DataType::kFLOAT &&
                engine->getBindingDataType(b)==nvinfer1::DataType::kFLOAT,"Expected float bindings");
        auto x=engine->getBindingDimensions(a), y=engine->getBindingDimensions(b);
        require(x.nbDims==4 && x.d[0]==1 && x.d[1]==3 && x.d[2]==416 && x.d[3]==416 &&
                y.nbDims==3 && y.d[0]==1 && y.d[1]==5 && y.d[2]==3549,"Expected mixed 416x416 engine");
        width=x.d[3];height=x.d[2];count=y.d[2];
        context.reset(engine->createExecutionContext());
        require(bool(context),"No execution context");
        gpu(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        for(auto &s:slots){
            void* ptr[2]{};
            gpu(cudaHostAlloc((void**)&s.in,width*height*3*sizeof(float),cudaHostAllocMapped));
            gpu(cudaHostAlloc((void**)&s.out,count*5*sizeof(float),cudaHostAllocMapped));
            gpu(cudaHostGetDevicePointer(&ptr[a],s.in,0));
            gpu(cudaHostGetDevicePointer(&ptr[b],s.out,0));
            fill_n(s.in,width*height*3,114.f/255.f);
            gpu(cudaEventCreate(&s.begin));
            gpu(cudaEventCreateWithFlags(&s.done,cudaEventBlockingSync));
            auto enqueue=[&](){require(context->enqueueV2(ptr,stream,nullptr),"Enqueue failed");};
            enqueue();gpu(cudaStreamSynchronize(stream));
            cudaGraph_t graph;
            gpu(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
            enqueue();gpu(cudaStreamEndCapture(stream,&graph));
            gpu(cudaGraphInstantiate(&s.graph,graph,nullptr,nullptr,0));
            gpu(cudaGraphDestroy(graph));
        }
        for(int i=0;i<20;i++) gpu(cudaGraphLaunch(slots[i%2].graph,stream));
        gpu(cudaStreamSynchronize(stream));
    }

    Input submit(int index,const uchar* bytes,int n){
        require(n>0 && n<=4194304,"Bad JPEG length");
        auto &s=slots[index];
        auto start=Clock::now();
        s.image=imdecode(Mat(1,n,CV_8U,const_cast<uchar*>(bytes)),IMREAD_COLOR);
        decodeMs+=1000*elapsed(start);
        require(!s.image.empty() && s.image.cols<=4096 && s.image.rows<=2160,"Bad JPEG dimensions");
        Input input(width,height,s.image.cols,s.image.rows);
        require(input.anchors.size()==size_t(count) && input.rw && input.rh,"Bad input grid");
        Mat small;
        resize(s.image,small,Size(input.rw,input.rh));
        fill_n(s.in,width*height*3,114.f/255.f);
        for(int y=0;y<small.rows;y++){
            auto row=small.ptr<Vec3b>(y);
            float* d=s.in+(y+input.padY)*width+input.padX;
            for(int x=0;x<small.cols;x++)for(int c=0;c<3;c++) d[x+c*width*height]=row[x][2-c]/255.f;
        }
        gpu(cudaEventRecord(s.begin,stream));
        gpu(cudaGraphLaunch(s.graph,stream));
        gpu(cudaEventRecord(s.done,stream));
        return input;
    }
    void collect(int i,Input& input,float* output){
        auto &s=slots[i];
        gpu(cudaEventSynchronize(s.done));
        gpu(cudaEventElapsedTime(output,s.begin,s.done));
        auto boxes=input.decode(s.out);
        int n=min<int>(64,boxes.size());
        output[1]=float(n);
        for(int j=0;j<n;j++){
            auto r=boxes[j].r;
            float* p=output+2+5*j;
            p[0]=r.x/input.ow;p[1]=r.y/input.oh;p[2]=r.width/input.ow;p[3]=r.height/input.oh;p[4]=boxes[j].score;
        }
    }
    ~Detector(){if(stream){cudaStreamSynchronize(stream);cudaStreamDestroy(stream);}}
};
static unique_ptr<Detector> detector;
}

extern "C" int nx_load(const char* path)try{
    live::detector=make_unique<live::Detector>();
    live::detector->load(path);
    return 0;
}catch(const exception& e){cerr<<e.what()<<endl;return -1;}

extern "C" int nx_pair(const uchar* a,int na,const uchar* b,int nb,float* output)try{
    auto &d=*live::detector;
    d.decodeMs=0;
    if(!nb){
        d.slots[1].image.release();
        output[322]=output[323]=0.f;
        auto visible=d.submit(0,a,na);
        d.collect(0,visible,output);
        output[644]=d.decodeMs;
        return 0;
    }
    auto visible=d.submit(0,a,na);
    auto infrared=d.submit(1,b,nb);
    d.collect(0,visible,output);
    d.collect(1,infrared,output+322);
    output[644]=d.decodeMs;
    return 0;
}catch(const exception& e){cerr<<e.what()<<endl;return -1;}

extern "C" int nx_preview(const float* rows,int n,const uchar** bytes)try{
    auto &d=*live::detector;
    bool single=d.slots[1].image.empty();
    Mat frame(single?736:432,1308,CV_8UC3,Scalar(20,20,20));
    for(int k=0;k<2;k++){
        auto &im=d.slots[k].image;
        if(im.empty())continue;
        int span=single?frame.cols:(k?540:768);
        double scale=min(double(span)/im.cols,double(frame.rows)/im.rows);
        int w=cvRound(im.cols*scale),h=cvRound(im.rows*scale);
        Mat view=frame(Rect((k?768:0)+(span-w)/2,(frame.rows-h)/2,w,h));
        resize(im,view,view.size());
        for(int j=0;j<n;j++){
            auto p=rows+8*j;
            if(int(p[0])!=k)continue;
            Scalar color=p[3]?Scalar(129,240,60):Scalar(34,195,255);
            Rect r(cvRound(p[4]*w),cvRound(p[5]*h),max(2,cvRound(p[6]*w)),max(2,cvRound(p[7]*h)));
            rectangle(view,r,color,2);
            string text="#"+to_string(int(p[1]))+" "+to_string(cvRound(p[2]*100))+"%";
            Point pt(max(0,min(w-89,r.x)),max(16,r.y-6));
            putText(view,text,pt,FONT_HERSHEY_SIMPLEX,.48,Scalar(0,0,0),3,LINE_AA);
            putText(view,text,pt,FONT_HERSHEY_SIMPLEX,.48,color,1,LINE_AA);
        }
    }
    require(imencode(".jpg",frame,d.jpeg,{IMWRITE_JPEG_QUALITY,86}),"Preview encoding failed");
    *bytes=d.jpeg.data();
    return int(d.jpeg.size());
}catch(const exception& e){cerr<<e.what()<<endl;return -1;}

extern "C" void nx_close(){live::detector.reset();}

#ifdef NX_STREAM_NVDEC
#include "nvdec.hpp"
#endif
