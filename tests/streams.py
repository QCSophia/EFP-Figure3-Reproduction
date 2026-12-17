"""Check all r1 seeds including the PYTHIA 8.226 Rndm::init state, not only seed labels."""
import json, hashlib
from pathlib import Path as P


def digest(seed):
    # Basics.cc:51-95; reproduce exact integer numerators over 2**48.
    ij,kl=divmod(seed,30082); ij%=31329
    i,j,k,l=(ij//177)%177+2,ij%177+2,(kl//169)%178+1,kl%169
    packed=bytearray()
    for _ in range(97):
        word=0
        for _ in range(48):
            i,j,k,l=j,k,((i*j)%179*k)%179,(53*l+1)%169
            word=(word<<1) | (int((l*k)%64 >= 32))
        packed.extend(word.to_bytes(6,'big'))
    return hashlib.sha256(packed).hexdigest()


def main():
    vendor=P('env/build/releases-pythia8226/src/Basics.cc')
    seeds=set(); states=set(); records={}
    for name,start in zip(('smoke','bench','stability','formal'),(0,1,2,3)):
        root=P('.') if name=='formal' else P('runs')/name
        batches=json.loads((root/'state/lock.json').read_text())['seeds']
        rows=[]; total={}
        for s,j,count,seed in batches:
            assert 0<seed<=900000000 and seed not in seeds
            assert seed==dict(qcd=102100001,w=307100001,top=601100001)[s]+100000*start+j
            assert 0<count<=512
            h=digest(seed); assert h not in states
            states.add(h);seeds.add(seed);total[s]=total.get(s,0)+count
            rows.append([s,j,seed,h])
        assert len(total)==3 and set(total.values())=={[100,1000,10000,200000][start]}
        records[name]=rows
    out=dict(source=vendor.as_posix(),source_sha256=hashlib.sha256(vendor.read_bytes()).hexdigest(),
             seed_count=len(seeds),distinct_initial_tables=len(states),
             schema=['sample','shard','seed','hash_of_97_six_byte_big_endian_entries'],stages=records)
    path=P('state/streams.json'); print('distinct seeds, initial tables:',len(seeds),len(states))
    if path.exists():assert json.loads(path.read_text())==out
    else:
        tmp=path.with_suffix('.pending');tmp.write_text(json.dumps(out,indent=1));tmp.rename(path)
if __name__=='__main__':main()
