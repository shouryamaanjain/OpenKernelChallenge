# src/{dg,dgc,rtw,cg}.cu = *_body.cu with the generated wgmma wrappers (wgss.inc: SS, wgrs.inc: RS) in place of the markers
root = '/home/ubuntu/okc-work/muse_bf16_proj/src/'
inc = {'// @@WGSS@@': open(root + 'wgss.inc').read(), '// @@WGRS@@': open(root + 'wgrs.inc').read()}
for name in ('dg', 'dgc', 'rtw', 'cg', 'wq', 'rtc', 'ol', 'wr'):
    body = open(root + name + '_body.cu').read()
    assert any(k in body for k in inc), name
    for k, v in inc.items():
        body = body.replace(k, v)
    open(root + name + '.cu', 'w').write(body)
    print('wrote', name + '.cu')
