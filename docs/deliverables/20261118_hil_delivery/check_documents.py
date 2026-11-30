"""Verify the three Word deliverables, unchanged case-form geometry and evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET
import zipfile

from PIL import Image
from docx import Document

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from build_documents import NAMES,TEMPLATE,ROOT

NS={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
W='{'+NS['w']+'}'


def text(path):
    with zipfile.ZipFile(path) as z:
        assert len(z.namelist())==len(set(z.namelist()))
        r=ET.fromstring(z.read('word/document.xml'))
        return '\n'.join(''.join(p.itertext()) for p in r.findall('.//w:p',NS))


def geometry(t):
    result=[]
    for row in t._tbl.findall('w:tr',NS):
        result.append([(int(c.find('w:tcPr/w:tcW',NS).get(W+'w')),
                        int(c.find('w:tcPr/w:gridSpan',NS).get(W+'val')) if c.find('w:tcPr/w:gridSpan',NS) is not None else 1)
                       for c in row.findall('w:tc',NS)])
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--review',type=Path,required=True)
    parser.add_argument('--index',type=Path,required=True)
    args=parser.parse_args()
    index=json.loads(args.index.read_text())
    assert len(index['cases'])==30
    assert index['requirements_sha256']==hashlib.sha256((ROOT/'tools/hil_recording/requirements.json').read_bytes()).hexdigest()
    assert sum(len(c['profiles']) for c in index['cases'])==103
    result=dict(passed=False,documents=[],case_count=30,profile_checks=103,case_form_preserved=False,
                concrete_operations=False,three_way_traceability=False,measured_results_matched=False,pdf_files=0)
    docs=sorted(args.output.glob('*.docx'));assert len(docs)==3
    assert not list(args.output.rglob('*.pdf'))
    render=json.loads((args.review/'word_render.json').read_text())
    contents={}
    for path in docs:
        content=text(path)
        contents[path.name]=content
        for banned in ['________','待验证','待审核','草稿','此前','之前','修改过程','版本对比','V2.1','V2.2','本表未预填','TODO']:
            assert banned not in content,(path,banned)
        assert all(c['id'] in content for c in index['cases'])
        if path.name.startswith('02_') or path.name.startswith('03_'):
            assert {f'YL-FU-{i:03d}' for i in range(1,31)} <= set(re.findall(r'YL-FU-\d{3}',content))
        pages=next(r['pages'] for r in render if r['file']==path.name)
        for page in range(1,pages+1):
            png=args.review/path.stem/f'page-{page:03d}.png'
            image=Image.open(png).convert('RGB')
            assert image.width>=700 and image.height>=1000
            assert abs(image.width/image.height-21/29.7)<.02
            # A page must contain body content in addition to its header/footer.
            pixels=image.load();dark=0
            for y in range(int(image.height*.13),int(image.height*.87),3):
                for x in range(int(image.width*.08),int(image.width*.94),3):
                    if max(pixels[x,y])<180:dark+=1
            assert dark>80,(path,page,'empty body')
        result['documents'].append(dict(file=path.name,pages=pages,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        for case in index['cases']:
            assert case['criterion'] in content,(path,case['id'],'criterion')
            for identifier in [case['id'],case['case'],case['tc'],case['clause'],case['report_ref']]:
                assert identifier in content,(path,identifier,'traceability')
    original=Document(TEMPLATE).tables
    cases=[t for t in Document(args.output/(NAMES['cases']+'.docx')).tables if len(t.rows)==10 and '记录标识' in t.cell(0,0).text]
    assert len(cases)==30
    for i,(before,after) in enumerate(zip(original,cases),1):
        a,b=geometry(before),geometry(after)
        assert len(a)==len(b)==10,(i,'row count')
        assert [len(r) for r in a]==[len(r) for r in b],(i,'merged cells')
        for row1,row2 in zip(a,b):
            for (width1,span1),(width2,span2) in zip(row1,row2):
                assert span1==span2 and abs(width1-width2)<=2,(i,'cell geometry',row1,row2)
        content=''.join(c.text for row in after.rows for c in row.cells)
        case=index['cases'][i-1]
        for label in ['记录标识','执行人','日期','用例编号','需求条款','标准条款','检测项目','检测条件','序号','操作描述','预期结果','实际结果','判定准则','结论']:
            assert label in content,(i,label)
        for label in ['Open Bag','安装','01 作业场景','02 算法配置','启动HIL仿真','停止仿真','测试记录','30项测试记录.txt','Ctrl+F','1.1','1.4','2.1','3.1','3.5']:
            assert label in content,(i,'missing concrete UI action',label)
        for line in case['setup']+case['actions']+case['records']:
            assert line in content,(i,'lost operation',line)
        for value in case['actual'].values():
            assert value in content,(i,'missing measured result')
        assert case['criterion'] in content
        assert '需规V2.3 §'+case['clause'] in content
        assert '报告§'+case['report_ref'] in content
        assert '启动适用工况' not in content and '按公共流程' not in content
    result['case_form_preserved']=True
    result['concrete_operations']=True
    result['three_way_traceability']=True
    report_content=contents[NAMES['report']+'.docx']
    for case in index['cases']:
        for value in case['actual'].values():assert value in report_content,(case['case'],'report actual mismatch')
    result['measured_results_matched']=True
    report=args.output/(NAMES['report']+'.docx')
    with zipfile.ZipFile(report) as z:
        embedded={hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist() if n.startswith('word/media/')}
    assert {p['sha256'] for p in index['pictures']} <= embedded,'Screenshot bytes changed or missing'
    result['passed']=True
    (args.review/'document_checks.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
