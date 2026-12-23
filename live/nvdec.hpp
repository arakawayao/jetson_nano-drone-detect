// Included only in the network library. Each camera owns a persistent NVDEC session.
#include <gst/app/gstappsink.h>
#include <gst/video/video.h>

namespace live {
struct Decoder {
    GstElement *pipe=nullptr,*src=nullptr,*sink=nullptr;
    GstClockTime duration=0;
    unique_ptr<Input> input;
    Mat packed;
    ~Decoder(){
        if(pipe)gst_element_set_state(pipe,GST_STATE_NULL);
        if(src)gst_object_unref(src);
        if(sink)gst_object_unref(sink);
        if(pipe)gst_object_unref(pipe);
    }
    void open(double fps){
        int num,den;
        gst_util_double_to_fraction(fps,&num,&den);
        duration=llround(GST_SECOND/fps/1000)*1000;
        GError* error=nullptr;
        pipe=gst_parse_launch("appsrc name=feed is-live=true format=time block=false "
            "! h264parse ! video/x-h264,stream-format=byte-stream,alignment=au "
            "! nvv4l2decoder disable-dpb=true enable-max-performance=true "
            "! nvvidconv ! video/x-raw,format=NV12 "
            "! appsink name=out sync=false async=false max-buffers=3 drop=false",&error);
        if(error){string why=error->message;g_error_free(error);throw runtime_error(why);}
        require(pipe,"Cannot create NVDEC pipeline");
        src=gst_bin_get_by_name(GST_BIN(pipe),"feed");
        sink=gst_bin_get_by_name(GST_BIN(pipe),"out");
        require(src && sink,"NVDEC endpoints missing");
        auto caps=gst_caps_new_simple("video/x-h264","stream-format",G_TYPE_STRING,"byte-stream",
             "alignment",G_TYPE_STRING,"au","framerate",GST_TYPE_FRACTION,num,den,nullptr);
        gst_app_src_set_caps(GST_APP_SRC(src),caps);
        gst_caps_unref(caps);
        require(gst_element_set_state(pipe,GST_STATE_PLAYING)!=GST_STATE_CHANGE_FAILURE,"NVDEC startup failed");
    }
    void push(uint64_t seq,const uchar* bytes,int n){
        require(n>4 && n<=4194304 && bytes[0]==0 && bytes[1]==0 &&
                (bytes[2]==1 || (bytes[2]==0 && bytes[3]==1)),"Invalid Annex B access unit");
        GstBuffer* b=gst_buffer_new_allocate(nullptr,n,nullptr);
        require(b,"Cannot allocate H.264 input");
        gst_buffer_fill(b,0,bytes,n);
        GST_BUFFER_PTS(b)=GST_BUFFER_DTS(b)=(seq+1)*duration;
        GST_BUFFER_DURATION(b)=duration;
        GST_BUFFER_FLAG_SET(b,GST_BUFFER_FLAG_MARKER);
        require(gst_app_src_push_buffer(GST_APP_SRC(src),b)==GST_FLOW_OK,"NVDEC input failed");
    }
    void submit(uint64_t seq,int index,bool preview){
        auto& d=*detector;
        auto& s=d.slots[index];
        auto start=Clock::now();
        auto sample=gst_app_sink_try_pull_sample(GST_APP_SINK(sink),5*GST_SECOND);
        if(!sample){
            auto bus=gst_element_get_bus(pipe);
            auto msg=gst_bus_pop_filtered(bus,GST_MESSAGE_ERROR);
            gst_object_unref(bus);
            if(msg){
                GError* err=nullptr;gchar* debug=nullptr;
                gst_message_parse_error(msg,&err,&debug);
                cerr<<err->message<<" "<<(debug?debug:"")<<endl;
                g_error_free(err);g_free(debug);gst_message_unref(msg);
            }
            throw runtime_error("NVDEC timeout or early EOS at frame "+to_string(seq));
        }
        auto release=[](GstSample* p){gst_sample_unref(p);};
        unique_ptr<GstSample,decltype(release)> owner(sample,release);
        auto buffer=gst_sample_get_buffer(sample);
        auto pts=GST_BUFFER_PTS(buffer);
        if(pts!=(seq+1)*duration){
            cerr<<"NVDEC frame "<<seq<<" camera "<<index<<" PTS "<<pts<<" expected "<<(seq+1)*duration<<endl;
            throw runtime_error("NVDEC timestamp mismatch");
        }
        GstVideoInfo info;
        require(gst_video_info_from_caps(&info,gst_sample_get_caps(sample)) &&
                GST_VIDEO_INFO_FORMAT(&info)==GST_VIDEO_FORMAT_NV12,"NV12 required");
        int w=info.width,h=info.height;
        require(w>=16 && w<=4096 && h>=16 && h<=2160 && w%2==0 && h%2==0,"Invalid NV12 shape");
        if(!input){
            input=make_unique<Input>(d.width,d.height,w,h);
            require(input->rw && input->rh && input->anchors.size()==size_t(d.count),"Invalid network grid");
            fill_n(s.in,d.width*d.height*3,114.f/255.f);
        }
        require(w==input->ow && h==input->oh,"Resolution changed within stream");
        GstVideoFrame mapped{};
        require(gst_video_frame_map(&mapped,&info,buffer,GST_MAP_READ),"Cannot map NV12");
        unique_ptr<GstVideoFrame,decltype(&gst_video_frame_unmap)> guard(&mapped,gst_video_frame_unmap);
        auto y=(uchar*)GST_VIDEO_FRAME_PLANE_DATA(&mapped,0);
        auto uv=(uchar*)GST_VIDEO_FRAME_PLANE_DATA(&mapped,1);
        int ys=GST_VIDEO_FRAME_PLANE_STRIDE(&mapped,0),us=GST_VIDEO_FRAME_PLANE_STRIDE(&mapped,1);
        require(ys>=w && us>=w,"Invalid NV12 stride");
        Mat im;
        if(ys==us && uv==y+size_t(ys)*h)im=Mat(h*3/2,w,CV_8U,y,ys);
        else{
            packed.create(h*3/2,w,CV_8U);
            Mat(h,w,CV_8U,y,ys).copyTo(packed.rowRange(0,h));
            Mat(h/2,w,CV_8U,uv,us).copyTo(packed.rowRange(h,h*3/2));
            im=packed;
        }
        d.decodeMs+=1000*elapsed(start);
        input->prepare(im,s.in);
        gpu(cudaEventRecord(s.begin,d.stream));
        gpu(cudaGraphLaunch(s.graph,d.stream));
        gpu(cudaEventRecord(s.done,d.stream));
        if(preview)cvtColor(im,s.image,COLOR_YUV2BGR_NV12);
    }
};
static unique_ptr<Decoder> channels[2];
}

extern "C" void nx_stream_close(){
    for(auto& ch:live::channels)ch.reset();
}
extern "C" int nx_stream_open(int views,double fps)try{
    require((views==1 || views==2) && fps>=1 && fps<=240,"Invalid stream configuration");
    gst_init(nullptr,nullptr);
    nx_stream_close();
    for(auto& s:live::detector->slots)s.image.release();
    for(int k=0;k<views;k++){
        live::channels[k]=make_unique<live::Decoder>();
        live::channels[k]->open(fps);
    }
    cerr<<"NVDEC ready: nvv4l2decoder disable-dpb=true NV12, views="<<views<<endl;
    return 0;
}catch(const exception& e){cerr<<e.what()<<endl;nx_stream_close();return -1;}
extern "C" int nx_stream_push(uint64_t seq,const uchar* a,int na,const uchar* b,int nb)try{
    require(live::channels[0] && bool(live::channels[1])==bool(nb),"Unexpected stream count");
    live::channels[0]->push(seq,a,na);
    if(nb)live::channels[1]->push(seq,b,nb);
    return 0;
}catch(const exception& e){cerr<<e.what()<<endl;return -1;}
extern "C" void nx_stream_eos(){
    for(auto& ch:live::channels)if(ch)gst_app_src_end_of_stream(GST_APP_SRC(ch->src));
}
extern "C" int nx_stream_pull(uint64_t seq,int preview,float* output)try{
    auto& d=*live::detector;
    d.decodeMs=0;
    output[322]=output[323]=0.f;
    for(int k=0;k<2;k++)if(live::channels[k])live::channels[k]->submit(seq,k,preview);
    for(int k=0;k<2;k++)if(live::channels[k])d.collect(k,*live::channels[k]->input,output+322*k);
    output[644]=d.decodeMs;
    return 0;
}catch(const exception& e){cerr<<e.what()<<endl;return -1;}
