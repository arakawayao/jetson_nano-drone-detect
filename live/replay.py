"""Local transport test only. Uses prior CSVs, never reports NX inference time."""
import cv2
import numpy as np
from test_fusion import records


class Replay:
    def __init__(self, folder):
        self.v = records(folder,'visible',1920,1080)
        self.i = records(folder,'infrared',640,512)

    def infer(self,seq,left,right):
        a,b = [cv2.imdecode(np.frombuffer(data,np.uint8),1) for data in (left,right)]
        self.frame = np.hstack([cv2.resize(a,(768,432)),cv2.resize(b,(540,432))])
        return self.v[seq],self.i[seq],None,None

    def preview(self,tracks):
        for t in tracks:
            for name,offset,w in [('rgb',0,768),('ir',768,540)]:
                if not t[name]:
                    continue
                x,y,b,h = t[name][:4]
                p = (offset+int(x*w),int(y*432))
                color = (129,240,60) if t['source']=='RGB+IR' else (34,195,255)
                cv2.rectangle(self.frame,p,(p[0]+int(b*w),p[1]+int(h*432)),color,2)
                label = 'ID '+str(t['id'])
                anchor = (p[0],min(425,int((y+h)*432)+19))
                cv2.putText(self.frame,label,anchor,0,.53,(0,0,0),3,cv2.LINE_AA)
                cv2.putText(self.frame,label,anchor,0,.53,color,1,cv2.LINE_AA)
        return cv2.imencode('.jpg',self.frame)[1].tobytes()
