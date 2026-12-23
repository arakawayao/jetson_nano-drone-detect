#include "tracking.hpp"
#include "frame_plan.hpp"
#include <iostream>
#include <stdexcept>

static void check(bool pass,const char* message){
    if(!pass)throw std::runtime_error(message);
}

static void pipelineTests(){
    for(auto plan:{drone::FramePlan{false,false},drone::FramePlan{true,false},drone::FramePlan{true,true}}){
        for(int count:{0,1,2,3,4,5,299,300,301,5000}){
            int ready[3]={-1,-1,-1},expected=0;
            auto finish=[&](int f){
                check(f==expected++,"out-of-order finish");
                check(ready[plan.left(f)]==f*2,"left slot mismatch");
                ready[plan.left(f)]=-1;
                if(plan.tiles){
                    check(ready[plan.right(f)]==f*2+1,"right slot mismatch");
                    ready[plan.right(f)]=-1;
                }
            };
            for(int i=0;i<count;++i){
                check(ready[plan.left(i)]==-1,"decode overwrote in-flight frame");
                plan.push(i,[&](int slot,int side){
                    check(slot>=0 && slot<plan.count() && ready[slot]==-1,"reusing a busy slot");
                    ready[slot]=i*2+side;
                },finish);
            }
            check(ready[plan.left(count)]==-1,"EOF read overwrote pending output");
            plan.drain(count,finish);
            check(expected==count && ready[0]+ready[1]+ready[2]==-3,"incomplete drain");
        }
    }
    std::cout<<"PIPELINE_TEST_OK"<<std::endl;
}

static void stabilityTests(){
    const Box a{{200,250,40,26},.75f}, b{{840,250,40,26},.80f};
    const Box dup{{205,251,43,27},.52f}, crane{{30,60,500,260},.92f};
    auto run=[](drone::TwoPass& tr,int frame,std::vector<Box> in){
        tr.update(in,frame);
        return in;
    };
    for(int missing:{3,21,22,31}){
        drone::TwoPass tr;
        tr.enableStability(20);
        auto first=run(tr,0,{a,b});
        check(first.size()==2 && first[0].id!=first[1].id,"bad initial IDs");
        for(int i=1;i<8;++i)run(tr,i,{a,b});
        for(int i=0;i<missing;++i){
            auto boxes=run(tr,8+i,{b});
            check(boxes.size()==1 && boxes[0].id==first[1].id,"wrong track while coasting");
        }
        Box moved=a;
        moved.r.x-=missing==3 ? 48.f : 16.f;
        auto boxes=run(tr,8+missing,{b,moved});
        check(boxes.size()==2 && boxes[0].id==first[1].id &&
              boxes[1].id==(missing==31?3:first[0].id),"wrong gap recovery");
    }
    drone::TwoPass tr;
    tr.enableStability(20);
    auto initial=run(tr,0,{dup,a,b});
    check(initial.size()==2 && tr.duplicates==1,"new overlapping duplicate");
    auto active=run(tr,1,{a,dup,b});
    check(active.size()==2 && tr.duplicates==2,"duplicate against measured track");
    Box adjacent=a; adjacent.r.x+=24;
    check(run(tr,2,{a,adjacent,b}).size()==3,"separate target was suppressed");
    for(int i=3;i<8;++i)run(tr,i,{a,adjacent,b});
    Box near=adjacent; near.r.x=a.r.x+8;
    check(run(tr,8,{a,near,b}).size()==3,"two existing close tracks were merged");
    drone::TwoPass locked;
    locked.enableStability(20);
    drone::SingleTarget single;
    for(int i=0;i<16;++i){
        auto boxes=run(locked,i,i<4 || i==15 ? std::vector<Box>{a} :
                     (i==4 ? std::vector<Box>{crane,a} : std::vector<Box>{crane}));
        single.select(boxes,i,locked.maxGap);
        if(i>=5 && i<15)check(boxes.empty(),"giant background box accepted");
        else check(boxes.size()==1 && boxes[0].id==1,"lost focus on observed drone");
    }
    auto closeup=run(locked,50,{crane});
    single.select(closeup,50,locked.maxGap);
    check(closeup.size()==1,"expired lock rejected new close-up");
    drone::TwoPass stale;
    stale.enableStability(20);
    for(int i=0;i<6;++i)run(stale,i,{a});
    for(int i=6;i<=12;++i)run(stale,i,{});
    auto unrelated=run(stale,13,{b});
    check(unrelated.size()==1 && unrelated[0].id==2,"distant new target stole stale ID");
    auto weak=a;weak.score=.14f;
    check(run(stale,14,{weak}).empty(),"weak detection revived stale ID");
    std::cout<<"STABILITY_TEST_OK"<<std::endl;
}

int main() {
    drone::TwoPass tracker;
    auto step=[&](int index,std::vector<Box> detections,std::vector<int> expected){
        tracker.update(detections,index);
        std::vector<int> ids;
        for(const auto& box:detections)ids.push_back(box.id);
        if(ids!=expected)throw std::runtime_error("Unexpected tracks at frame "+std::to_string(index));
    };
    const Box a{{12,22,28,24},.91f}, b{{280,80,32,26},.85f};
    Box weak=b;weak.score=.15f;
    step(0,{a,b},{1,2});
    step(1,{b,a},{2,1});
    step(2,{a,weak},{1,2});
    step(3,{b},{2});
    step(4,{b,a},{2,1});
    step(5,{},{});
    step(6,{a,b},{1,2});
    step(23,{a,weak},{3});
    if(tracker.restored!=3 || tracker.weakMatches!=1)throw std::runtime_error("Wrong recovery count");
    std::cout<<"TRACKING_TEST_OK"<<std::endl;
    stabilityTests();
    pipelineTests();
}
