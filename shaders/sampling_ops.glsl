// Top-k candidates over a vocabulary (op 32), shared by the model decode
// shaders.
shared float sort_value[256];
shared uint sort_id[256];
void top_candidates() {
    for(uint i=lane;i<256;i+=64) {
        uint n=row*256+i;
        sort_value[i]=n>=p.c ? -1.0/0.0 : readf(p.a+(p.e==0 ? n : 2*n+1));
        sort_id[i]=n>=p.c ? 0xffffffffu : p.e==0 ? n : w[p.a+2*n];
    }
    barrier();
    for(uint k=2;k<=256;k*=2) for(uint j=k/2;j>0;j/=2) {
        for(uint pair=lane;pair<128;pair+=64) {
            uint i=(pair/j)*2*j+pair%j, other=i+j;
            float a=sort_value[i],b=sort_value[other];
            uint ia=sort_id[i],ib=sort_id[other];
            bool after=a<b || (a==b && ia>ib);
            if(after==((i&k)==0)) {
                sort_value[i]=b; sort_value[other]=a;
                sort_id[i]=ib; sort_id[other]=ia;
            }
        }
        barrier();
    }
    if(lane<p.d) {
        uint dest=p.b+2*(row*p.d+lane);
        w[dest]=sort_id[lane]; put(dest+1,sort_value[lane]);
    }
}
