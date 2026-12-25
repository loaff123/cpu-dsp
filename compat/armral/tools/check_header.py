#!/usr/bin/env python3
"""check_header.py <ArmRAL armral.h> <compat armral.h>: compare the declarations
(types, enumerators, prototypes) token by token after removing comments."""
import re,sys,subprocess
def decls(path):
    src=subprocess.run(['aarch64-linux-gnu-gcc','-fpreprocessed','-dD','-E','-P','-x','c',path],capture_output=True,text=True).stdout
    src=re.sub(r'#.*','',src)
    src=' '.join(src.split())
    stmts=[s.strip() for s in re.split(r';',src)]
    out=set()
    for s in stmts:
        s=re.sub(r'\s*([(),*{}=\[\]])\s*',r'\1',s)
        if 'armral' in s or 'ARMRAL' in s or 'LDPC_BASE' in s: out.add(s)
    return out
a=decls(sys.argv[1]); b=decls(sys.argv[2])
for s in sorted(a-b): print('ONLY REF:',s[:300])
for s in sorted(b-a): print('ONLY MINE:',s[:300])
