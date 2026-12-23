#pragma once

namespace drone {
// All GPU work is ordered on one stream. An output slot is reusable only after
// finish() has consumed it, including the host-side CSV and video submission.
struct FramePlan {
    bool tiles, pipeline;
    int count() const {return pipeline ? 3 : 2;}
    int left(int frame) const {return !tiles ? frame%2 : (pipeline ? (frame%3)*2%3 : 0);}
    int right(int frame) const {return tiles ? (left(frame)+1)%count() : left(frame);}

    template<class Submit,class Finish>
    void push(int frame,Submit submit,Finish finish) const {
        submit(left(frame),0);
        // In the 3-slot ring, L(i) is free while L(i-1),R(i-1) are in flight.
        // R(i) reuses L(i-1), so it must be submitted AFTER finish(i-1).
        if((!tiles || pipeline) && frame>0)finish(frame-1);
        if(tiles)submit(right(frame),1);
        if(tiles && !pipeline)finish(frame);
    }
    template<class Finish> void drain(int frames,Finish finish) const {
        if(frames && (!tiles || pipeline))finish(frames-1);
    }
};
}
