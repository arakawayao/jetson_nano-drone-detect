#pragma once
// ByteTrack-inspired two-pass association for the one-class drone detector.
// Inputs are raw detection coordinates. Predictions guide assignments only.
#include <opencv2/video/tracking.hpp>
#include <algorithm>
#include <cmath>
#include <vector>

struct Box { cv::Rect2f r; float score; int id=0; };
namespace drone {
using std::vector;
using cv::Rect2f;
inline float overlap(Rect2f a, Rect2f b) {
    float area=(a&b).area();
    return area/std::max(1.e-6f,a.area()+b.area()-area);
}
inline float centerDistance(Rect2f a,Rect2f b){
    const auto dx=(a.x-b.x+(a.width-b.width)*.5f)/std::max(a.width,b.width);
    const auto dy=(a.y-b.y+(a.height-b.height)*.5f)/std::max(a.height,b.height);
    return std::hypot(dx,dy);
}
// Rectangular minimum-cost assignment. Each row can select a private dummy.
inline vector<int> assign(const vector<vector<float>>& cost, int cols) {
    int n=cost.size(), m=cols+n;
    vector<double> u(n+1),v(m+1);
    vector<int> row(m+1),prev(m+1),result(n,-1);
    for(int i=1;i<=n;++i) {
        row[0]=i;
        vector<double> slack(m+1,1e10);
        vector<bool> used(m+1,false);
        int j=0;
        do {
            used[j]=true;
            int r=row[j],best=0;
            double delta=1e10;
            for(int k=1;k<=m;++k) if(!used[k]) {
                double value=(k<=cols ? cost[r-1][k-1] : (k-cols==r ? 1. : 1e5))-u[r]-v[k];
                if(value<slack[k]) {slack[k]=value; prev[k]=j;}
                if(slack[k]<delta) {delta=slack[k];best=k;}
            }
            for(int k=0;k<=m;++k) {
                if(used[k]) {u[row[k]]+=delta;v[k]-=delta;}
                else slack[k]-=delta;
            }
            j=best;
        } while(row[j]!=0);
        do {
            int k=prev[j];row[j]=row[k];j=k;
        } while(j!=0);
    }
    for(int j=1;j<=cols;++j) if(row[j]) result[row[j]-1]=j-1;
    return result;
}
struct Motion {
    int id,last,hits=1;
    cv::KalmanFilter kf{8,4};
    Rect2f seen,pred;
    static cv::Mat measurement(Rect2f r) {
        return (cv::Mat_<float>(4,1) << r.x+r.width/2,r.y+r.height/2,r.width,r.height);
    }
    Motion(int number,int frame,Rect2f r):id(number),last(frame),seen(r),pred(r) {
        cv::setIdentity(kf.transitionMatrix);
        cv::setIdentity(kf.measurementMatrix);
        for(int i=0;i<4;++i) kf.transitionMatrix.at<float>(i,4+i)=1;
        measurement(r).copyTo(kf.statePost.rowRange(0,4));
        float s=std::max(4.f,r.height);
        cv::setIdentity(kf.errorCovPost, cv::Scalar(s*s*.04f));
    }
    void predict(int frame) {
        float s=std::max(4.f,seen.height);
        for(int i=0;i<4;++i) {
            float pos=s*(i<2 ? .065f : .035f);
            float vel=s*(i<2 ? .035f : .008f);
            float err=s*(i<2 ? .08f : .13f);
            kf.processNoiseCov.at<float>(i,i)=pos*pos;
            kf.processNoiseCov.at<float>(i+4,i+4)=vel*vel;
            kf.measurementNoiseCov.at<float>(i,i)=err*err;
            kf.transitionMatrix.at<float>(i+4,i+4)=i>=2 ? .65f : (frame-last>1 ? .80f : .98f);
        }
        auto s1=kf.predict();
        float w=std::clamp(s1.at<float>(2),seen.width*.65f,seen.width*1.45f);
        float h=std::clamp(s1.at<float>(3),seen.height*.65f,seen.height*1.45f);
        pred={s1.at<float>(0)-w/2,s1.at<float>(1)-h/2,w,h};
    }
    void correct(Box& b,int frame,bool resetMotion=false){
        if(resetMotion){
            // Old velocity and covariance are unreliable after an occlusion.
            int count=hits;
            *this=Motion(id,frame,b.r);
            hits=count+1;
            b.id=id;
            return;
        }
        kf.correct(measurement(b.r)); seen=b.r; last=frame; ++hits; b.id=id;
    }
    float recoveryCost(const Box& b,int frame) const {
        const int gap=frame-last;
        const float ratio=b.r.area()/std::max(1.f,seen.area());
        if(hits<4 || ratio<.45f || ratio>2.2f) return 1e5f;
        // For a coasting track allow a bounded move relative to the last observation.
        const float d=std::min(centerDistance(pred,b.r),centerDistance(seen,b.r));
        const float gate=std::min(2.f,1.f+.12f*gap);
        if(d>gate) return 1e5f;
        return .50f*d/gate+.20f*std::abs(std::log(ratio))+.15f*(1-b.score)
              +.10f*(1-overlap(pred,b.r))+.05f*std::min(1.f,gap/30.f);
    }
    float cost(const Box& b,int frame,bool weak) const {
        const auto& r=b.r;
        float area_ratio=r.area()/std::max(1.f,seen.area());
        if(area_ratio<.32f || area_ratio>3.1f) return 1e5f;
        float ov=overlap(pred,r);
        if(weak) return ov>=.20f ? 1-ov : 1e5f;
        int gap=frame-last;
        float dx=(r.x+r.width*.5f-pred.x-pred.width*.5f)/std::max(pred.width,r.width);
        float dy=(r.y+r.height*.5f-pred.y-pred.height*.5f)/std::max(pred.height,r.height);
        float dist=std::hypot(dx,dy);
        float gate=std::min(1.6f,.64f+.10f*gap);
        if(ov<.15f && (gap==1 || hits<2 || dist>gate))return 1e5f;
        return .62f*(1-ov)+.24f*std::min(1.f,dist/gate)+.08f*(1-b.score)+.004f*gap;
    }
};
struct TwoPass {
    int next=1,weakMatches=0,restored=0,duplicates=0;
    bool stable=false;
    int maxGap=16;
    vector<Motion> tracks;
    void enableStability(double fps){
        stable=true;
        maxGap=std::clamp(int(std::lround(fps*1.5)),16,90);
    }
    void update(vector<Box>& boxes,int frame) {
        tracks.erase(std::remove_if(tracks.begin(),tracks.end(),[&](const Motion& t){
            return frame-t.last>(t.hits>=4 ? maxGap : (t.hits>=2 ? 16 : 2));
        }),tracks.end());
        for(auto& tr:tracks)tr.predict(frame);
        vector<int> high,low;
        for(size_t i=0;i<boxes.size();i++) (boxes[i].score>=.25f ? high:low).push_back(i);
        auto associate=[&](const vector<int>& idx,bool weak,bool recover=false) {
            if(idx.empty())return;
            vector<int> active;
            for(size_t i=0;i<tracks.size();++i){
                auto& t=tracks[i];
                if(t.last==frame || (weak && (frame-t.last>2 || t.hits<2)))continue;
                if(stable && ((frame-t.last>2 && t.hits>=4)!=recover))continue;
                active.push_back(i);
            }
            vector<vector<float>> costs(active.size(),vector<float>(idx.size()));
            for(size_t i=0;i<active.size();i++)for(size_t j=0;j<idx.size();j++){
                const auto& t=tracks[active[i]];
                const auto& b=boxes[idx[j]];
                costs[i][j]=recover ? t.recoveryCost(b,frame) : t.cost(b,frame,weak);
            }
            auto matches=assign(costs,idx.size());
            for(size_t i=0;i<active.size();i++)if(matches[i]>=0){
                auto& t=tracks[active[i]];
                if(t.last+1<frame)restored++;
                if(weak)weakMatches++;
                t.correct(boxes[idx[matches[i]]],frame,recover);
            }
        };
        associate(high,false);
        associate(low,true);
        auto duplicate=[&](int j){
            const auto& r=boxes[j].r;
            for(const auto& b:boxes)if(b.id && overlap(r,b.r)>.48f && centerDistance(r,b.r)<.30f){
                ++duplicates;
                return true;
            }
            return false;
        };
        if(stable){
            // A stale track must never take a match away from a currently visible one.
            high.erase(std::remove_if(high.begin(),high.end(),[&](int i){return boxes[i].id!=0;}),high.end());
            std::stable_sort(high.begin(),high.end(),[&](int a,int b){return boxes[a].score>boxes[b].score;});
            high.erase(std::remove_if(high.begin(),high.end(),duplicate),high.end());
            associate(high,false,true);
        }
        for(int j:high)if(!boxes[j].id){
            if(stable && duplicate(j))continue;
            boxes[j].id=next++;
            tracks.emplace_back(boxes[j].id,frame,boxes[j].r);
        }
        boxes.erase(std::remove_if(boxes.begin(),boxes.end(),[](const Box &b){return !b.id;}),boxes.end());
    }
};

// Select only measured boxes. Keep the internal multi-target tracker independent.
struct SingleTarget {
    int id=0,last=-1,consecutive=0,rejected=0;
    Rect2f seen;
    void select(vector<Box>& boxes,int frame,int maxGap){
        if(boxes.empty())return;
        const bool locked=id && frame-last<=maxGap && consecutive>=2;
        const Box* best=nullptr;
        float bestRank=-1.f;
        for(const auto& b:boxes){
            float rank=b.score;
            if(locked){
                float ratio=b.r.area()/std::max(1.f,seen.area());
                if(b.id==id)rank+=2.f;
                else if(ratio>6.f && (b.r&seen).area()>.5f*seen.area()){
                    // A large background proposal enclosing the last small drone.
                    ++rejected;
                    continue;
                }else if(ratio>.4f && ratio<2.5f && centerDistance(seen,b.r)<1.5f)rank+=.35f;
            }
            if(rank>bestRank){best=&b;bestRank=rank;}
        }
        if(!best){boxes.clear();return;}
        Box selected=*best;
        consecutive=(selected.id==id && last+1==frame) ? consecutive+1 : 1;
        id=selected.id;last=frame;seen=selected.r;
        boxes.assign(1,selected);
    }
};
}
