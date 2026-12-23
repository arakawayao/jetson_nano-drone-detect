#pragma once
#include <future>

// Time the full batch, including worker launch/join. Each worker owns its output.
template<class Job> double imageRate(int count,int workers,const Job& job){
    auto start=Clock::now();
    if(workers==1){
        for(int i=0;i<count;++i)job(i);
    }else{
        vector<future<void>> futures;
        for(int k=0;k<workers;++k)futures.emplace_back(async(launch::async,[&,k]{
            for(int i=k;i<count;i+=workers)job(i);
        }));
        for(auto& f:futures)f.get();
    }
    return count/elapsed(start);
}

static void jpegBench(const string& path){
    constexpr int count=24;
    vector<Mat> images(count),reference(count);
    vector<vector<uchar>> encoded(count);
    const vector<int> options{IMWRITE_JPEG_QUALITY,95};
    VideoCapture capture(decoderPipe(path,false,false),CAP_GSTREAMER);
    for(int i=0;i<count;i++){
        Mat nv12;
        require(capture.read(nv12) && nv12.type()==CV_8UC1,"Need 24 NV12 sample frames");
        cvtColor(nv12,images[i],COLOR_YUV2BGR_NV12);
        require(imencode(".jpg",images[i],encoded[i],options),"Reference JPEG encode failed");
        reference[i]=imdecode(encoded[i],IMREAD_COLOR);
        require(!reference[i].empty(),"Reference JPEG decode failed");
    }
    capture.release();
    for(int round=0;round<3;round++)for(int pass=0;pass<2;pass++){
        int workers=(round+pass)%2==0 ? 1 : 3;
        vector<vector<uchar>> bytes(count);
        vector<Mat> decoded(count);
        double encode=imageRate(count,workers,[&](int i){
            require(imencode(".jpg",images[i],bytes[i],options),"JPEG encode failed");
        });
        double decode=imageRate(count,workers,[&](int i){decoded[i]=imdecode(encoded[i],IMREAD_COLOR);});
        for(int i=0;i<count;i++){
            require(bytes[i]==encoded[i],"JPEG byte mismatch");
            require(!decoded[i].empty() && norm(decoded[i],reference[i],NORM_INF)==0,"JPEG pixel mismatch");
        }
        cout<<"JPEG round="<<round<<" workers="<<workers<<" samples="<<count<<" quality=95 encode_fps="<<encode
            <<" decode_fps="<<decode<<" identical=1"<<endl;
    }
}

static int codecBench(int argc,char**argv)try{
    require(argc==4 || argc==6,"--codec video.mp4 jpeg | --codec video.mp4 {copy|wrap} output.mp4 expected");
    string mode=argv[3];
    if(mode=="jpeg" && argc==4){jpegBench(argv[2]);return 0;}
    require(argc==6 && (mode=="copy" || mode=="wrap"),"Bad video codec mode");
    bool fast=mode=="wrap";
    Encoder encoder;
    Mat image;
    auto start=Clock::now();
    VideoCapture capture(decoderPipe(argv[2],false,fast),CAP_GSTREAMER);
    require(capture.isOpened(),"Cannot open codec input");
    for(;;){
        if(fast)encoder.pool->take(image);
        if(!capture.read(image))break;
        if(!encoder.count)encoder.open(argv[4],image.cols,image.rows*2/3,capture.get(CAP_PROP_FPS),fast);
        encoder.push(image);
    }
    encoder.finish();
    capture.release();
    double seconds=elapsed(start);
    require(encoder.count>0 && encoder.count==stoi(argv[5]),"Video codec frame count mismatch");
    cout<<"VIDEO mode="<<mode<<" frames="<<encoder.count<<" seconds="<<seconds<<" fps="<<encoder.count/seconds<<endl;
    return 0;
}catch(const exception& ex){cerr<<"CODEC ERROR "<<ex.what()<<endl;return 1;}
