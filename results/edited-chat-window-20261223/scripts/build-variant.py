# builds a shell driver from another core source with the llama.cpp libraries of build/core-mac (run from the repository root):
# build-variant.py DIR_WITH_CORE_CPP_AND_H OUT_BINARY DRIVER_CPP   (env EXTRA_CXX, EXTRA_LD: more flags)
import json,subprocess,sys,re,os
root=os.getcwd(); d,out,test=sys.argv[1:4]; B=root+'/build/core-mac'; S=root+'/android/engine-service/src/main/cpp'
cc=[c for c in json.load(open(B+'/compile_commands.json')) if c['file'].endswith('/moeflash-core.cpp')][0]['command']
def comp(src,o):
    c=cc.replace('-I'+S,os.environ.get('EXTRA_CXX','')+' -I'+d+' -I'+S); c=re.sub(r' -o \S+ ',' -o '+o+' ',c); c=re.sub(r' -c \S+$',' -c '+src,c)
    subprocess.check_call(c,shell=True,cwd=B)
comp(d+'/moeflash-core.cpp',out+'.core.o')
t=d+'/moeflash-core-test-new.cpp'; open(t,'w').write(open(test).read()); comp(t,out+'.test.o')
l=subprocess.check_output(['ninja','-t','commands','moeflash-core-test'],cwd=B,text=True).splitlines()[-1]
l=re.sub(r'CMakeFiles/moeflash-core-test.dir/moeflash-core-test.cpp.o',out+'.test.o '+out+'.core.o',l).replace('-o moeflash-core-test',os.environ.get('EXTRA_LD','')+' -o '+out).replace(' libmoeflash_core.a','')
subprocess.check_call(l,shell=True,cwd=B); print('built',out)
