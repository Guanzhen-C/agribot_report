"""Update Word fields and render page PNGs using an isolated LibreOffice; no PDF."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import tempfile
import xml.etree.ElementTree as ET
import zipfile

import uno

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'20261116_hil_templates'))
from export_documents import props


def ranges(text):
    for item in text.createEnumeration():
        if item.supportsService('com.sun.star.text.TextTable'):
            for name in item.getCellNames():
                yield from ranges(item.getCellByName(name))
        elif item.supportsService('com.sun.star.text.Paragraph'):
            yield item


def select_page(doc, number, anchors):
    cursor=doc.CurrentController.ViewCursor
    cursor.jumpToPage(number)
    if cursor.Page==number:return
    if number in anchors:
        cursor.gotoRange(anchors[number],False)
        if cursor.Page==number:return
    # Repeated table headers can make jumpToPage select the preceding page.
    for paragraph in ranges(doc.Text):
        cursor.gotoRange(paragraph.Start,False)
        first=cursor.Page
        anchors.setdefault(first,paragraph.Start)
        cursor.gotoRange(paragraph.End,False)
        last=cursor.Page
        anchors.setdefault(last,paragraph.End)
        # A long form-cell paragraph can span a page without either endpoint
        # lying on it. Find a character on that page rather than skipping it.
        for target in range(first+1,last):
            if target in anchors:continue
            low,high=0,len(paragraph.String)
            while low<=high:
                middle=(low+high)//2
                anchor=paragraph.Text.createTextCursorByRange(paragraph.Start)
                anchor.goRight(middle,False)
                cursor.gotoRange(anchor,False)
                if cursor.Page==target:
                    anchors[target]=anchor;break
                if cursor.Page<target:low=middle+1
                else:high=middle-1
    if number in anchors:
        cursor.gotoRange(anchors[number],False)
        if cursor.Page==number:return
    raise RuntimeError('Cannot select rendered page '+str(number))


def normalize_core(path):
    with zipfile.ZipFile(path) as z:
        entries=[(i,z.read(i.filename)) for i in z.infolist()]
    assert len(entries)==len({i.filename for i,_ in entries})
    with tempfile.NamedTemporaryFile(dir=path.parent,suffix='.docx.tmp',delete=False) as f:
        temporary=Path(f.name)
    try:
        with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED) as z:
            for info,data in entries:
                if info.filename=='_rels/.rels':
                    root=ET.fromstring(data)
                    for relation in root:
                        if relation.get('Target')=='docProps/core.xml':
                            relation.set('Type','http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties')
                    data=ET.tostring(root,encoding='utf-8',xml_declaration=True)
                z.writestr(info,data)
        temporary.replace(path)
    finally:
        if temporary.exists():temporary.unlink()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--review',type=Path,required=True)
    args=parser.parse_args()
    work,output,review=args.work.resolve(),args.output.resolve(),args.review.resolve()
    sources=sorted((work/'generated').glob('*.docx'))
    assert len(sources)==3
    output.mkdir(parents=True,exist_ok=True);review.mkdir(parents=True,exist_ok=True)
    name='hil_delivery_word_'+str(os.getpid())
    command=['libreoffice','-env:UserInstallation='+(work/'lo-final').as_uri(),
             '--headless','--nologo','--nodefault','--norestore',
             '--accept=pipe,name='+name+';urp;StarOffice.ComponentContext']
    process=subprocess.Popen(command,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
    desktop=None;result=[]
    try:
        local=uno.getComponentContext()
        resolver=local.ServiceManager.createInstanceWithContext('com.sun.star.bridge.UnoUrlResolver',local)
        for _ in range(120):
            try:
                context=resolver.resolve('uno:pipe,name='+name+';urp;StarOffice.ComponentContext');break
            except Exception:time.sleep(.15)
        else:raise RuntimeError('Private LibreOffice listener unavailable')
        desktop=context.ServiceManager.createInstanceWithContext('com.sun.star.frame.Desktop',context)
        for path in sources:
            doc=desktop.loadComponentFromURL(path.as_uri(),'_blank',0,
                props(Hidden=True,ReadOnly=False,UpdateDocMode=3,MacroExecutionMode=4))
            if doc is None:raise RuntimeError('Could not load '+str(path))
            try:
                for _ in range(2):
                    doc.TextFields.refresh();doc.refresh()
                cursor=doc.CurrentController.ViewCursor
                cursor.jumpToLastPage();pages=cursor.Page
                doc.TextFields.refresh()
                target=output/path.name
                doc.storeAsURL(target.as_uri(),props(FilterName='Office Open XML Text',Overwrite=True))
                directory=review/path.stem;directory.mkdir(exist_ok=True)
                hashes=[];anchors={}
                for number in range(1,pages+1):
                    select_page(doc,number,anchors)
                    png=directory/f'page-{number:03d}.png'
                    doc.storeToURL(png.as_uri(),props(FilterName='writer_png_Export',
                        FilterData=props(PageNumber=number,PixelWidth=1600,PixelHeight=2263)))
                    hashes.append(hashlib.sha256(png.read_bytes()).hexdigest())
                assert len(set(hashes))==pages,'Repeated page export'
                expected={f'page-{i:03d}.png' for i in range(1,pages+1)}
                for stale in directory.glob('page-*.png'):
                    if stale.name not in expected:stale.unlink()
                result.append(dict(file=target.name,pages=pages,
                    sha256=hashlib.sha256(target.read_bytes()).hexdigest(),page_png_sha256=hashes))
                print(target.name,'pages',pages,flush=True)
            finally:doc.close(True)
            normalize_core(target)
            result[-1]['sha256']=hashlib.sha256(target.read_bytes()).hexdigest()
    finally:
        if desktop:desktop.terminate()
        try:process.wait(timeout=15)
        except subprocess.TimeoutExpired:process.terminate();process.wait(timeout=10)
    (review/'word_render.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':main()
