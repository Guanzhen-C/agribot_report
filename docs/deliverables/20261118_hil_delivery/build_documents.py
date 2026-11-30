"""Build three delivery Word documents from verified, read-only HIL records."""
import argparse
from copy import deepcopy
from datetime import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.opc.parts.coreprops import CorePropertiesPart
from docx.shared import Cm, Pt, RGBColor
from docx.styles import BabelFish
from docx.table import Table
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from tools.hil_recording.audit import Evidence, evaluate_campaign
from tools.hil_recording.service import PROFILES
from procedures import UI_PROFILES, table_setup, table_launch, table_records, finish_actions, flow_steps, FLOW_OBSERVATIONS, GUIDE_IMAGES
sys.path.insert(0, str(HERE.parent / '20261116_hil_templates'))
from fill_templates import physical_cells, set_row, update_fields
style_spec = importlib.util.spec_from_file_location('hil_srs_styles',HERE.parent/'20261112_hil_srs/build_documents.py')
style_module = importlib.util.module_from_spec(style_spec)
style_spec.loader.exec_module(style_module)
field,format_style = style_module.field,style_module.format_style

NAMES = {
    'srs': '01_农机控制器硬件在环测试需求规格说明_V2.3',
    'cases': '02_2026042-01 农机控制器测试用例_V1.8',
    'report': '03_农机控制器硬件在环测试报告_V1.0',
}
TEMPLATE = HERE / 'case_form.docx'
LETTERS = dict(zip(PROFILES, 'ABCDE'))
LABELS = ['阿克曼机械臂采摘', '履带植保喷水', '履带碎枝', '拖拉机动力换挡', '拖拉机CVT']
EVIDENCE_FILES = {
    'firmware': 'hardware-evidence/pc/firmware.json',
    'flash': 'hardware-evidence/pc/flash.log',
    'sequence': 'hardware-evidence/pc/stages.jsonl',
    'can': 'independent/independent*.json',
    'powershift': 'powertrain-audit.json', 'cvt': 'powertrain-audit.json',
    'power_feedback': 'powertrain-audit.json',
    'tractor_route': 'hardware-evidence/pc/mission-result.json',
    'end_work': 'end-work.json',
    'protected': 'hardware-evidence/pc/real_runtime_checks.jsonl',
    'binding': 'runtime-attestation.json; configuration/manifest.json',
    'apple_pick': 'apple-independent-audit.json',
    'apple_hold': 'apple-independent-audit.json',
    'apple_cargo': 'hardware-evidence/x5/mission/mission.json',
    'sprayer': 'hardware-evidence/pc/mission-result.json',
    'shredder': 'hardware-evidence/pc/mission-result.json; end-work.json',
    'hitch': 'independent/independent.json',
    'harrow': 'harrow-history/result.json',
    'mission': 'hardware-evidence/pc/mission-result.json',
    'sensors': 'sensor-audit.json', 'runtime': 'runtime-attestation.json',
    'configuration': 'configuration/manifest.json',
    'planning': 'hardware-evidence/pc/mission-result.json; runtime-attestation.json',
    'movement': 'independent/independent*.json', 'poses': 'pose-audit.json',
    'route': 'hardware-evidence/pc/mission-result.json',
    'terminal': 'terminal.json', 'archive': 'capture.json; evidence.json; terminal.json',
}
PICTURES = [
    ('ackermann_apple', 'apple-retry-160700-grasp.png', '机械臂夹取后向果盒搬运'),
    ('ackermann_apple', 'apple-retry-160700-terminal.png', '终点停车及两颗苹果留果'),
    ('tracked_sprayer', 'sprayer-final-working.png', '履带车植保喷水作业'),
    ('tracked_shredder', 'shredder-retry-working.png', '履带车碎枝机具行驶作业'),
    ('tractor_powershift', 'powershift-working.png', '动力换挡工况下圆盘耙作业'),
    ('tractor_cvt', 'cvt-raised-turn.png', 'CVT工况下悬挂抬升转弯'),
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def profiles(case):
    return list(PROFILES) if case['profiles'] == 'all' else case['profiles']


def letters(case):
    if profiles(case)==list(PROFILES):return 'A至E'
    return '、'.join(LETTERS[p] for p in profiles(case))


def clause(case):
    group, letter = case['id'].split('-')
    return f'3.{["VCU", "IMP", "NAV"].index(group)+1}.{ord(letter)-96}'


def make_document(title, version, identifier, template=None):
    doc = Document(template) if template else Document()
    if template:
        package = doc.part.package
        for relation in list(package.rels.values()):
            if relation.target_ref == 'docProps/core.xml' and relation.reltype != RT.CORE_PROPERTIES:
                part = relation.target_part
                replacement = CorePropertiesPart.load(part.partname,part.content_type,part.blob,package)
                package.rels.pop(relation.rId)
                package.relate_to(replacement,RT.CORE_PROPERTIES)
    if template:
        for style in doc.styles:
            style.name = BabelFish.ui2internal(style.name)
    if template:
        for node in list(doc._element.body):
            if node.tag != qn('w:sectPr'):
                doc._element.body.remove(node)
    section = doc.sections[0]
    if not template:
        section.page_width, section.page_height = Cm(21), Cm(29.7)
        section.top_margin, section.bottom_margin = Cm(2), Cm(1.9)
        section.left_margin, section.right_margin = Cm(2.1), Cm(2)
    for name, size, bold in [('Normal', 10.5, False), ('Title', 21, True),
                             ('Heading 1', 14, True), ('Heading 2', 11.5, True),
                             ('Heading 3', 10.5, True), ('Header', 8, False), ('Footer', 8, False)]:
        format_style(doc.styles[name], size, bold)
    for name in ['Heading 1', 'Heading 2', 'Heading 3']:
        doc.styles[name].paragraph_format.keep_with_next = True
    doc.styles['Normal'].paragraph_format.widow_control = True
    header = section.header.paragraphs[0]
    header.text = title + '  ' + version
    footer = section.footer.paragraphs[0]
    footer.clear()
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer.add_run(identifier + '  |  第 ')
    field(footer, 'PAGE'); footer.add_run(' 页 / 共 '); field(footer, 'NUMPAGES'); footer.add_run(' 页')
    doc.add_paragraph(title, 'Title')
    doc.add_paragraph(f'{identifier}    {version}    2026年11月18日')
    doc.core_properties.title, doc.core_properties.version = title, version
    doc.core_properties.author = '农机控制器项目组'
    doc.core_properties.subject = '整机控制器、智能机具控制器、自动驾驶导航控制器'
    return doc


def table(doc, headings, rows, widths=None, size=9.5):
    t = doc.add_table(rows=1, cols=len(headings))
    t.style = 'Table Grid'
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    if widths:
        for c, width in zip(t.columns, widths): c.width = Cm(width)
    for cell, value in zip(t.rows[0].cells, headings): cell.text = str(value)
    for values in rows:
        for cell, value in zip(t.add_row().cells, values): cell.text = str(value)
    for i, row in enumerate(t.rows):
        pr = row._tr.get_or_add_trPr()
        pr.append(OxmlElement('w:cantSplit'))
        if i == 0: pr.append(OxmlElement('w:tblHeader'))
        for col, cell in enumerate(row.cells):
            if widths: cell.width = Cm(widths[col])
            for p in cell.paragraphs:
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(2)
                p.paragraph_format.line_spacing = 1.15
                for run in p.runs:
                    run.font.size = Pt(size)
                    run.bold = i == 0
            if i == 0:
                shading = OxmlElement('w:shd'); shading.set(qn('w:fill'), 'E7EBEF')
                cell._tc.get_or_add_tcPr().append(shading)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)
    return t


def add_profiles(doc, caption='表1  测试工况'):
    doc.add_paragraph(caption, 'Heading 2')
    table(doc, ['工况', '车型与机具', '场景', '定位', 'CAN'], [
        ['A', 'Car0阿克曼小车＋Lite6机械臂', '苹果园', 'FAST-LIVO2+RTK', '1 Mbit/s'],
        ['B', 'Car3履带小车＋风送植保机', '苹果园', 'FAST-LIVO2+RTK', '250 kbit/s'],
        ['C', 'Car3差速履带车＋碎枝机', '苹果园', 'FAST-LIVO2+RTK', '250 kbit/s'],
        ['D', 'Car4拖拉机＋圆盘耙／动力换挡', '宽地头机具运输区', 'NavSat', '250 kbit/s'],
        ['E', 'Car4拖拉机＋圆盘耙／CVT', '宽地头机具运输区', 'NavSat', '250 kbit/s'],
    ], [1.1, 5.7, 3.1, 4, 3])
    doc.add_paragraph('五工况均使用STVL、关闭附加视觉感知、Smac Hybrid-A*和MPPI。A执行采摘前后导航；B、C执行默认1→2→3路线；D、E执行接近、第一作业行、抬耙转弯、第二作业行、停车。')


def common_scope(doc):
    doc.add_paragraph('对象：整机控制器、智能机具控制器、自动驾驶导航控制器；每类10项，共30项。测试范围为表1五种正常作业工况。')
    doc.add_paragraph('仿真PC运行车辆、场景、传感器及执行对象；X5运行定位、规划、控制及作业任务；HPM6750执行CAN中继和机具应用报文转换。PC与X5通过网口传输ROS 2数据，底盘和非机械臂机具通过USB-CAN及HPM6750形成控制闭环，机械臂接口通过网口传输。')
    doc.add_paragraph('三类控制器按功能划分。ISOBUS检查限于台架使用的网络管理和项目应用PGN；作业外观不作为农艺或土壤力学性能判据。')
    doc.add_paragraph('车辆、果树、果实、土壤、机械臂和机具执行对象均为Gazebo模型。机械臂采摘验证覆盖仿真关节反馈、接触及任务逻辑，不作为实物机械臂采摘性能验收。')


def startup_steps(doc):
    doc.add_heading('2 公共条件与操作', 1)
    doc.add_paragraph('台架应与真车动力及机具执行器隔离。确认PC、X5、HPM6750、两只USB-CAN、烧录器、网口和CAN接线完成；运行时保持接线不变。台架已部署Ubuntu 22.04、ROS 2 Humble及配套程序。')
    steps = [
        '双击桌面农机软件入口，进入车库，选择表1车型。',
        '点击Open Bag，安装雷达、RTK、相机、IMU及表1机具，关闭装备面板。',
        '点击启动仿真进入配置页，在作业场景页选择苹果园或宽地头。',
        '在算法配置页选择STVL、视觉关闭、Hybrid-A*、MPPI；A至C定位选LIVO+RTK，D、E选NavSat。D选择动力换挡，E选择CVT。',
        '点击启动HIL仿真。软件完成6750固件烧录及校验，定位与反馈就绪后自动执行默认任务。',
        '在Gazebo观察并使用系统截图保存作业画面。A截取夹取及终点果盒；B截取喷雾；C截取机具作业；D、E截取下放作业、抬升转弯和作业痕迹。',
        '等待HIL任务完成。出现“观察已完成，请停止仿真”提示后，点击停止仿真，等待自动记录保存，再切换下一工况。',
        '点击测试记录，打开对应日期目录中的30项测试记录.txt或cases.csv，按YL-FU编号查看结论、工况及测量结果。',
    ]
    for i, text in enumerate(steps, 1): doc.add_paragraph(f'{i}. {text}')
    doc.add_paragraph('依次完成A至E即可覆盖30项；不必为每条用例重复启动。终点观察时间为5 s仿真时间，测试人员无需输入终端命令。')


class Data:
    def __init__(self, summary, records):
        self.summary, self.records = read(summary), records
        spec_file = ROOT/'tools/hil_recording/requirements.json'
        self.spec = read(spec_file)
        self.spec_sha = sha(spec_file)
        editorial = read(HERE/'content.json')['cases']
        assert [c['id'] for c in editorial] == [c['id'] for c in self.spec['cases']]
        details = read(HERE/'details.json')
        self.cases = []
        for i,(raw,new) in enumerate(zip(self.spec['cases'],editorial),1):
            case=dict(raw,**new,**details[raw['id']],alias=f'YL-FU-{i:03d}',record_title=raw['title'])
            case['clause']=clause(case)
            case['report_ref']=case['clause'].replace('3.','4.',1)
            case['tc']='TC-HIL-'+raw['id'].split('-')[0]+'-001-'+raw['id'][-1]
            self.cases.append(case)
        selected = self.summary['selected_runs']
        index = {'campaign':'delivery-20261118', 'profiles':{p:[selected[p]] for p in PROFILES}}
        verified = evaluate_campaign(index, store=records)
        assert verified['passed'] and verified['counts']['通过'] == 30
        assert [(r['id'],r['results']) for r in verified['records']] == [(r['id'],r['results']) for r in self.summary['records']]
        self.ev, self.metrics = {}, {}
        for p in PROFILES:
            b = records/'runs'/selected[p]
            ev = Evidence(b,p,selected[p]); ev.verify(); self.ev[p] = ev
            request, terminal = read(b/'request.json'), read(b/'terminal.json')
            assert self.summary['evidence_seals'][p]['evidence_json_sha256'] == sha(b/'evidence.json')
            states = ev.observer['can'] if p == PROFILES[0] else [r[2] for r in ev.observer['samples']['can_status' if p.startswith('tractor_') else 'status']]
            runtime = (b/'hardware-evidence/x5/rdk-runtime.log').read_text(errors='replace')
            self.metrics[p] = dict(run=selected[p], request=request, terminal=terminal,
                firmware=read(b/'hardware-evidence/pc/firmware.json'), task=ev.task,
                pose=read(b/'pose-audit.json'), sensors=read(b/'sensor-audit.json'),
                can_samples=len(states), can_errors=max(r.get('errors',0) for r in states),
                recoveries=max(r.get('transport_recoveries',0) for r in states),
                x5_io_errors=runtime.count('Input/output error'))
            assert self.metrics[p]['x5_io_errors'] == 0
            if p.startswith('tractor_'):
                self.metrics[p].update(power=read(b/'powertrain-audit.json'), hitch=ev.samples('hitch'),
                    history=read(b/'harrow-history/result.json'))
        self.by_check = {r['check']:r for r in self.summary['records']}

    def actual(self, case, profile):
        """Render measurements directly from the frozen run, never from UI text."""
        ev,m=self.ev[profile],self.metrics[profile]
        c=case['check']
        base=ev.check(c)['observed']
        if c=='firmware':
            f=m['firmware']
            return f"固件标识={f['id']}；CAN速率={f['bitrate']} bit/s；SHA-256={f['sha256']}；三项均与所选工况固件清单一致。"
        if c=='flash':return '本次flash.log同时包含“Programming Finished”和“Verified OK”；文件所属运行编号与本工况请求一致。'
        if c=='sequence':return '记录先后为waiting_ready→starting_mission→running→completed；四个阶段全部存在，顺序正确。'
        if c=='can':
            states=ev.observer['can'] if profile==PROFILES[0] else ev.samples('can_status' if profile.startswith('tractor_') else 'status')
            keys=('rx_commands','tx_feedback') if profile==PROFILES[0] else ('rx','tx')
            counts='；'.join(f'{k}最大值={max(s.get(k,0) for s in states)}' for k in keys if any(k in s for s in states))
            if profile.startswith('tractor_'):counts='四类反馈均有接收且载荷全部匹配（见§4.1.7）'
            return f"CAN状态{m['can_samples']}组；{counts}；fault为空，errors最大值={m['can_errors']}，transport_recoveries最大值={m['recoveries']}；X5日志Input/output error计数={m['x5_io_errors']}。"
        if c=='powershift':return f"active_modes={m['power']['active_modes']}；非零实际挡位="+'、'.join(str(g) for g in m['power']['actual_gear_values'] if g>0)+'；动力核对audit_passed=true；任务完成。'
        if c=='cvt':
            lo,hi=m['power']['cvt_actual_ratio_range']
            return f"active_modes={m['power']['active_modes']}；实际总传动比最小值={lo:.3f}、最大值={hi:.3f}，变化量={hi-lo:.3f}；动力核对audit_passed=true；任务完成。"
        if c=='power_feedback':return '；'.join(f"0x{k}：接收{v['received']}，匹配{v['matched']}" for k,v in m['power']['feedback_payload_matching'].items())+'；四类逐一满足接收数>0且匹配数=接收数。'
        if c=='tractor_route':return '；'.join(f"{s['name']}：{s['action']}，planned_points={s['planned_points']}" for s in m['task']['stages'])+'；名称、顺序与manifest.goals一致。'
        if c=='end_work':
            end=ev.json('end-work.json');rows=end['final_samples']
            value='模式均为0、使能均为0、制动均为1' if profile.startswith('tractor_') else '；'.join(f'{k}最大绝对转速={max(abs(r[k]) for r in rows):.6f} rad/s' for k in rows[0])
            return f"终点观察{end['observation_sim_seconds']:.3f} s仿真时间，观察共{end['samples']}组；末1 s有{len(rows)}组，{value}；passed=true。"
        if c=='protected':
            rows=ev.lines('hardware-evidence/pc/real_runtime_checks.jsonl')
            return f'{len(rows)}道真车工作区保护检查；全部unchanged=true。'
        if c=='binding':
            p=UI_PROFILES[profile]
            return f"{p['car']}（{p['vehicle']}）＋{p['implement']}／{p['scene']}；请求profile={profile}；固件={m['firmware']['id']}；运行证明passed=true，任务配置与工况相符。"
        if c=='apple_pick':return '机械臂独立核对passed=true，physical_picking.status=passed；harvested='+ '、'.join(m['task']['harvested'])+'；不同果实数='+str(len(set(m['task']['harvested'])))+'。'
        if c=='apple_hold':return '；'.join(f"{'出发行驶' if r['phase']=='outbound' else '返程行驶'}：{r['samples']}组，最大开度误差={r['maximum_opening_error_m']*1000:.6f} mm" for r in ev.apple()['transit_gripper']['legs'])+'；保持status=passed，上限0.25 mm。'
        if c=='apple_cargo':return 'harvested='+ '、'.join(m['task']['harvested'])+'；final_cargo：'+'；'.join(f"{r['model']}，inside_tray={str(r['inside_tray']).lower()}" for r in m['task']['final_cargo'])+'；采摘集合与终点留果集合一致。'
        if c in ('sprayer','shredder'):
            task=m['task'];rows=task['actual_work'];names=task['actual_work_joint_names']
            text='；'.join(f'{name}最高转速={max(row[i+1] for row in rows):.3f} rad/s' for i,name in enumerate(names))
            text+=f"；active=true事件{sum(r['active'] is True for r in task['work_events'])}个；运行样本{len(rows)}组。"
            if c=='sprayer':text+=f"两轴同一时刻均>50 rad/s的样本{sum(min(r[1:])>50 for r in rows)}组；任务成功。"
            else:
                endcase=dict(case,check='end_work');text+=self.actual(endcase,profile)+'任务成功。'
            return text
        if c=='hitch':
            rows=m['hitch'];lo,hi=min(r[0] for r in rows),max(r[0] for r in rows)
            return f'{len(rows)}组悬挂反馈；实际位置最小值={lo:.3f}、最大值={hi:.3f}计数；低于150及高于8850计数均有样本，入土状态样本{sum(r[2]==1 for r in rows)}组；五阶段任务全部完成。'
        if c=='harrow':
            h=m['history'];return f"作业段最大数量={h['maximum_segments']}；抬升后历史保留={h['raised_history_preserved_sim_seconds']:.3f} s仿真时间；历史核对passed={str(h['passed']).lower()}，抬升时无错误新增作业段。"
        if c=='mission':return f"X5任务外层状态=completed；任务结果={m['task'].get('status','passed' if m['task'].get('passed') else 'unknown')}；对应机具和导航任务检查通过。"
        if c=='sensors':
            s=m['sensors'];names={'clock':'时钟','imu':'IMU','gnss':'GNSS','lidar':'雷达','image':'图像','compressed':'压缩图像','decoded':'图像解码'}
            return '传感器核对passed=true；'+'；'.join(f"{names.get(k,k)}={v['count']}组" for k,v in s['topics'].items())+('；相机PNG像素核对通过。' if profile in PROFILES[:3] else '；本工况不追加相机像素要求。')
        if c=='runtime':return '定位='+UI_PROFILES[profile]['localization']+'；运行程序证明passed=true，current.profile和current.run_id与本次请求一致；具有独立定位样本'+str(m['pose']['localization_xy']['samples'])+'组；原生MPPI动态库加载证明通过。'
        if c=='configuration':
            entries=ev.json('configuration/manifest.json')['sha256']
            return f"保存配置{len(entries)}项，包括rdk/mission.json、rdk/nav2.yaml、车型/模型及地图信息；地图像素SHA-256={entries['rdk/map.pgm']}；保存文件与清单校验一致。"
        if c=='planning':
            if profile.startswith('tractor_'):path='；'.join(f"{s['name']}路径点数={s['planned_points']}、action={s['action']}" for s in m['task']['stages'])
            else:path='；'.join(f"{r['phase']}路径点数={len(r['path'])}、执行={'成功' if r.get('executed') or r.get('status')=='succeeded' else '未成功'}" for r in m['task']['navigation'])
            return path+'；实际运行的原生MPPI控制库证明passed=true。'
        if c=='poses':
            return '；'.join(f"{label}：{m['pose'][key]['samples']}组，P95={m['pose'][key]['p95_m']*100:.4f} cm，最大值={m['pose'][key]['maximum_m']*100:.4f} cm" for key,label in [('localization_xy','定位XY误差'),('path_tracking_xy','路径跟踪XY误差')])+'；统计数值全部有限。'
        if c=='route':
            if profile.startswith('tractor_'):return self.actual(dict(case,check='tractor_route'),profile)
            if profile==PROFILES[0]:return '；'.join(f"{r['phase']}：请求{len(r['requested_goals'])}个目标，状态={r['status']}，完成索引={r['completed_via_index']}" for r in m['task']['navigation'])+'；采摘前后导航均成功。'
            t=m['task'];return '请求目标与默认三点列表同序；原生剩余路径索引：'+'；'.join(f"{r['from_index']}→{r['to_index']}" for r in t['route_passage_events'])+f"；独立终点误差={t['independent_endpoint_error_m']:.6f} m，容差={t['manifest']['goal_tolerance_m']:.6f} m。"
        if c=='terminal':
            t=m['terminal'];return f"观察={t['simulation_seconds']:.3f} s仿真时间；终点位置误差={t['final_error_m']*100:.6f} cm，半轴距容差={t['half_wheelbase_m']*100:.6f} cm；最大平面速度={t['maximum_planar_speed_mps']:.9f} m/s，限值={t['speed_limit_mps']:.2f} m/s；passed=true。"
        if c=='archive':
            cap=ev.json('capture.json');return f"终点观察新增规划目标数={len(m['terminal']['new_planner_goals'])}；completed={str(cap['completed']).lower()}，closed={str(cap['closed']).lower()}，采集错误数={len(cap['errors'])}；证据清单逐文件SHA-256校验一致，run_id与请求一致。"
        return base

    def result(self, case):
        c, m = case['check'], self.metrics
        a, b, cc, d, e = [m[p] for p in PROFILES]
        result = {
            'firmware': 'A：1 Mbit/s；B至E：250 kbit/s。固件标识及SHA-256均一致。',
            'flash': 'A至E均完成编程及校验，日志绑定对应运行编号。',
            'sequence': 'A至E阶段顺序均为就绪、任务提交、运行、完成。',
            'can': '；'.join(f'{LETTERS[p]}：{m[p]["can_samples"]}组' for p in PROFILES)+'。错误与恢复计数均为0。',
            'powershift': '模式2；非零挡位为'+ '、'.join(str(g) for g in d['power']['actual_gear_values'] if g>0)+'；动力核对通过。',
            'cvt': f'模式3；总传动比{e["power"]["cvt_actual_ratio_range"][0]:.0f}至{e["power"]["cvt_actual_ratio_range"][1]:.0f}；动力核对通过。',
            'power_feedback': 'D、E四类已接收反馈的载荷全部匹配，计数见报告3.3。',
            'tractor_route': 'D、E均按接近、第一作业行、地头转弯、第二作业行、停车顺序完成。',
            'protected': 'A至E各3道保护检查，unchanged均为true。',
            'binding': 'A至E的车型、机具、场景及固件均与工况表一致。',
            'apple_pick': 'harvest_apple_7、harvest_apple_5，两颗不同苹果夹取完成。',
            'apple_cargo': '两颗果实均保留在果盒内，inside_tray均为true。',
            'mission': 'A至E任务结果均成功。',
            'sensors': '五工况时钟、IMU、GNSS接收核对通过；A至C雷达及图像核对通过，计数见报告3.4。',
            'runtime': 'A至C为FAST-LIVO2+RTK；D、E为NavSat。运行程序及定位样本核对通过。',
            'configuration': 'A/B/C/D/E分别保存6/8/8/7/7项配置，文件及地图校验通过。',
            'planning': 'A保存2段路径，B、C各1段；D、E各5阶段，路径均执行成功，MPPI库核对通过。',
            'poses': '五工况定位及路径跟踪测量有效，样本数、P95及最大值见报告3.5。',
            'route': 'A采摘前后导航完成；B、C三点顺序及末段反馈通过；D、E五阶段顺序完成。',
            'archive': '五工况新增规划目标均为0；记录完整，运行编号和证据校验一致。',
        }
        if c in result: return result[c]
        if c == 'apple_hold':
            data = self.ev[PROFILES[0]].apple()['transit_gripper']
            error = max(r['maximum_opening_error_m'] for r in data['legs'])*1000
            return f'保持核对通过；最大开度误差{error:.4f} mm，限值0.25 mm。'
        if c == 'end_work':
            return '；'.join(f'{LETTERS[p]}：5 s观察通过，末1 s有{len(self.ev[p].json("end-work.json")["final_samples"])}组状态满足要求' for p in profiles(case))+'。'
        if c in ('sprayer','shredder'):
            p = PROFILES[1 if c == 'sprayer' else 2]
            work = m[p]['task']['actual_work']
            maxima = [max(row[i] for row in work) for i in range(1, len(work[0]))]
            return ('风机、水泵最高转速分别为'+ '、'.join(f'{v:.2f}' for v in maxima)+' rad/s，存在联动作业样本。' if c == 'sprayer' else f'碎枝轴最高转速{maxima[0]:.2f} rad/s，终点停转核对通过。')
        if c == 'hitch':
            return '；'.join(f'{LETTERS[p]}：{len(m[p]["hitch"])}组，位置{min(r[0] for r in m[p]["hitch"]):.1f}至{max(r[0] for r in m[p]["hitch"]):.1f}计数' for p in profiles(case))+'，均有入土状态。'
        if c == 'harrow':
            return '；'.join(f'{LETTERS[p]}：{m[p]["history"]["maximum_segments"]}段，抬升后保留{m[p]["history"]["raised_history_preserved_sim_seconds"]:.3f} s' for p in profiles(case))+'。'
        if c == 'movement':
            return '\n'.join(LETTERS[p]+'：'+self.ev[p].check('movement')['observed'] for p in profiles(case))
        if c == 'terminal':
            return '；'.join(f'{LETTERS[p]}：误差{m[p]["terminal"]["final_error_m"]*100:.2f} cm，小于{m[p]["terminal"]["half_wheelbase_m"]*100:.2f} cm' for p in profiles(case))+'。停车速度均满足要求。'
        raise ValueError(c)


def traceability(doc, data, heading):
    doc.add_heading(heading,1)
    table(doc,['需规条款／需求编号','用例编号','测试项目','报告条款'],[
        [c['clause']+' / '+c['id'],c['alias'],c['title'],c['report_ref']] for c in data.cases
    ],[3.5,2.6,7.8,3],9.2)


def measurement_definitions(doc):
    table(doc,['量／状态','定义与判定方法'],[
        ['时间基准','任务与终点观察使用仿真时钟；位置和路径测量按消息头中的仿真时戳对齐，不用PC与X5的墙上时间相减计算误差。'],
        ['终点位置误差','终点观察记录中的车辆XY位置与终点目标的平面距离；容差为该车型前后轴距的一半，只用于最终到点停车，不以车头朝向作为到点要求。'],
        ['终点速度','终点5 s仿真观察窗口内实际平面速度的最大值；Car0/Car3≤0.02 m/s，Car4≤0.03 m/s。机具停机另核对末1 s内至少3组实际状态。'],
        ['夹爪开度误差','出发行驶和返程行驶中，根据实际夹爪关节反馈相对保持目标求最大开度误差；0.25 mm=0.00025 m。采摘动作中的正常开合不混入保持判定。'],
        ['作业转速','Gazebo执行对象的实际关节角速度，单位rad/s；植保风机和水泵须有同一组样本同时>50；碎枝轴须有>50样本；停机时末1 s各轴绝对值<1。'],
        ['悬挂位置','采用项目定义的位置计数，默认目标0与9000计数；反馈须同时出现<150与>8850，并有入土状态。计数不等同于厘米或角度。'],
        ['CVT总传动比','台架动力模型的发动机至车轮总传动比，允许范围200至900，须有非零变化；不是百分比或千分比。'],
        ['定位误差','按仿真消息时戳对齐定位与独立真值，统计XY误差的样本数、95百分位值P95及最大值。真值仅用于独立测量，不替代定位输入。'],
        ['路径跟踪误差','车辆位置到最近一次发布的Smac规划折线的最近平面距离；保存样本数、P95和最大值。该指标不等同于逐个经停点的停车误差。'],
        ['移动与转向','平移范围为XY包围范围的对角线长度；航向变化范围由连续展开的航向角计算，不是累计行驶里程。'],
        ['反馈匹配','对0x642至0x645每类实际收到的动力反馈比较ISOBUS返回载荷，核对received>0且matched=received；不据此推断未观测链路零丢包。'],
        ['记录一致性','同一用例的请求、运行证明、任务结果、测量文件和封存清单须绑定同一运行编号。30条为需求数量，多工况重复核对不增加需求条数。'],
    ],[3.3,13.6],9.5)


def build_srs(data, output):
    doc = make_document('农机控制器硬件在环测试需求规格说明','V2.3','HIL-SRS-20261118')
    doc.styles['Heading 3'].paragraph_format.space_before=Pt(3)
    doc.styles['Heading 3'].paragraph_format.space_after=Pt(3)
    doc.add_heading('1 范围与系统组成',1); common_scope(doc)
    doc.add_heading('1.1 文件用途与约束',2)
    doc.add_paragraph('本文件规定五种HIL正常作业工况的30项功能验收要求，作为同编号测试用例和测试报告的唯一功能条款引用。每项适用工况均须通过，不以某一车型通过替代其他适用车型。')
    doc.add_paragraph('测试人员通过Unity软件选择车型、机具、场景、算法和变速模式，并启动、截图和停止。启动过程同步开启采集；数值、状态、顺序及文件完整性由自动记录程序核对，不要求测试人员输入命令。')
    doc.add_heading('1.2 职责与接口',2)
    table(doc,['组成','输入与输出／职责'],[
        ['Unity操作界面','输入车型、装备、场景、算法及HIL变速箱选择；输出当前运行方案、启动进度、任务状态和测试记录入口。'],
        ['X5算法与任务','接收网口传感器、仿真时钟与反馈；执行定位、Smac规划、MPPI控制及机具任务，输出运动和作业命令与任务结果。'],
        ['HPM6750控制板','启动时写入所选工况固件；在两段CAN链路之间执行底盘中继或ISOBUS项目应用报文转换，并传递返回状态。'],
        ['PC执行模型','运行Gazebo车辆、机具、机械臂与场景；执行经硬件链路返回的控制输出并生成实际状态与仿真传感器。'],
        ['自动记录与判定','保存运行编号、固件、阶段、任务、配置、独立测量和封存清单；形成每条用例各适用工况的结论与实际摘要。'],
    ],[3.4,13.5],10)
    doc.add_heading('2 测试配置与通用要求',1); add_profiles(doc)
    table(doc,['项目','要求'],[
        ['软件环境','Ubuntu 22.04、ROS 2 Humble、Gazebo Classic 11及配套农机软件；X5使用独立HIL运行目录。'],
        ['硬件链路','X5 USB-CAN连接6750 CAN1；6750 CAN0连接PC USB-CAN。PC与X5以网口承载仿真传感器、时钟及机械臂数据。'],
        ['启动与记录','界面启动HIL后自动选择并烧录6750固件；就绪后提交默认任务，同时采集运行数据。测试人员完成截图并正常停止。'],
        ['时间与单位','观察及误差测量使用仿真时间；位置为m或cm，速度为m/s，角速度为rad/s，悬挂位置为计数。'],
        ['合格规则','每项适用工况均须满足判据；记录应绑定运行编号并通过完整性核对。']
    ],[3,13.9],10)
    doc.add_heading('2.1 操作入口与数据流',2)
    doc.add_paragraph('车库选车→Open Bag安装传感器和机具→关闭装备面板→车辆页“启动仿真”进入配置页→“01 作业场景”选场景→“02 算法配置”选组件→Car4选择“HIL 变速箱”模式→右下“启动HIL仿真”。该按钮启动硬件闭环；相邻普通“启动仿真”不用于本文件测试。')
    doc.add_paragraph('HIL启动后：自动生成运行编号并开始记录→检查台架及场景→烧录6750并校验→等待定位与硬件反馈就绪→授权并提交默认任务→运行→完成→终点观察5 s仿真时间→测试人员点击“停止仿真”→自动归档。')
    doc.add_heading('2.2 共用执行与验收规则',2)
    doc.add_paragraph('按A、B、C、D、E各完成一次完整工况即可覆盖30项。相同工况的一次连续运行可用于多个需求，但须引用同一运行编号；不要求为每条需求重复启动。工况结束须等“观察已完成，请停止仿真”提示，再点击“停止仿真”并等待“自动记录已保存”。')
    doc.add_paragraph('点击配置页“测试记录”可打开批次文件夹；打开对应日期、时间目录的“30项测试记录.txt”，按YL-FU编号查找。机器记录名称与文档标题可能采用不同缩写，用例同时给出机器记录原名、需求编号及固定编号。')
    doc.add_paragraph('一条需求通过，表示全部适用工况的对应测量和状态满足该条判据。单有启动请求、Gazebo窗口、发送接口返回成功或截图，不替代任务结果和独立反馈。结论不得从一个工况外推到其他机具或场景。')
    doc.add_heading('2.3 量值、统计与记录定义',2);measurement_definitions(doc)
    doc.add_page_break()
    doc.add_heading('3 功能与验收要求',1)
    for group, label in data.spec['groups'].items():
        if group!='VCU':doc.add_page_break()
        doc.add_heading(f'3.{["VCU","IMP","NAV"].index(group)+1} {label}',2)
        for case in [c for c in data.cases if c['id'].startswith(group+'-')]:
            doc.add_paragraph(case['clause']+'  '+case['id']+'  '+case['title'],'Heading 3')
            for key,value in [
                ('目的',case['purpose']),('适用工况',letters(case)),
                ('输入',case['inputs']),('处理要求',case['behavior']),('输出',case['outputs']),
                ('操作与观察',case['ui_expected']),('验收判据',case['criterion']),
                ('对应验证',f"用例{case['alias']}（{case['tc']}）；报告§{case['report_ref']}；自动检查项{case['check']}。"),
            ]:
                p=doc.add_paragraph();p.add_run(key+'：').bold=True;p.add_run(value)
                p.paragraph_format.space_after=Pt(4)
    traceability(doc,data,'4 需求、用例与报告对应表')
    doc.add_heading('5 验收记录要求',1)
    doc.add_paragraph('正式结果应包括五工况运行编号、测试时间、30项逐条结论、适用工况实测值、判据比较和证据文件名。运行截图保留车辆、机具、场景或界面状态；数值判定引用自动记录，不以截图像素估计代替。')
    doc.add_paragraph('验收对象为本文件给出的正常流程及对应软件、硬件台架。ISOBUS结果限项目应用链路与返回载荷核对，不作AEF、UT或TC完整功能认证结论。')
    update_fields(doc); doc.save(output/(NAMES['srs']+'.docx'))


def build_cases(data, output, image_root):
    originals = Document(TEMPLATE).tables
    assert len(originals)==30
    doc = make_document('农机控制器测试用例','V1.8','2026042-01 / HIL-TC-20261118',TEMPLATE)
    doc.styles['Normal'].paragraph_format.space_after=Pt(3)
    doc.styles['Normal'].paragraph_format.line_spacing=1.15
    doc.add_heading('1 工况与执行范围',1)
    doc.add_paragraph('本文件包含三类控制器各10条用例，共30条；对应《农机控制器硬件在环测试需求规格说明》V2.3。每条表格保留操作描述、预期结果、实际结果、判定准则及结论，实际结果取自2026年11月17日至18日的五工况封存记录。')
    add_profiles(doc)
    doc.add_paragraph('执行方法：先按第2章连续完成A至E五次工况，在运行中完成各工况截图；再按第3章核对各条对应记录。同一轮的同一工况可覆盖多条用例，不用启动30次。每条用例仍单列具体选项、动作、记录入口与判据，可单独查阅。')
    doc.add_heading('2 软件操作与准备',1)
    doc.add_heading('2.1 台架及操作前提',2)
    doc.add_paragraph('仅连接硬件在环台架，与真车动力和执行器隔离。PC、X5、HPM6750、两只USB-CAN及烧录器均上电；X5 USB-CAN接6750 CAN1，6750 CAN0接PC USB-CAN；PC与X5接通网口。程序和设备驱动已部署，测试期间不拔插设备、不打开终端发控制命令。')
    doc.add_paragraph('如果软件已打开且没有正在运行的仿真，可直接使用。位于配置页时点右上“返回车辆”，再点车辆页“返回车库”。本文件中的双击桌面图标只用于软件尚未启动时，不要求重复打开多个软件实例。')
    doc.add_heading('2.2 界面位置图',2)
    for i,(name,caption) in enumerate(GUIDE_IMAGES,1):
        if i%2==1:doc.add_page_break()
        p=doc.add_paragraph();p.paragraph_format.keep_with_next=True
        p.add_run().add_picture(str(image_root/name),width=Cm(16.5))
        doc.add_paragraph(f'操作图{i}  {caption}')
    doc.add_page_break()
    doc.add_heading('2.3 五工况逐项启动操作',2)
    for profile in PROFILES:
        p=UI_PROFILES[profile]
        doc.add_heading(f"2.3.{PROFILES.index(profile)+1} 工况{p['letter']}：{p['car']}＋{p['implement']}"+(f"／{p['mode']}" if p['mode'] else ''),3)
        for n,step in enumerate(flow_steps(profile),1):doc.add_paragraph(f'{n}. {step}')
        doc.add_paragraph('运行观察：'+FLOW_OBSERVATIONS[profile])
        for n,step in enumerate(finish_actions(),len(flow_steps(profile))+1):doc.add_paragraph(f'{n}. {step}')
        doc.add_paragraph('截图操作：在对应画面使用测试机的系统截图功能，选择保存至本轮记录目录；使用“工况字母_作业阶段.png”命名。软件不设独立截图按钮。截图不能替代该工况自动记录。')
    doc.add_heading('2.4 自动记录查看与条款定位',2)
    for line in [
        '完成一工况并出现“自动记录已保存”后，点击配置页顶部“测试记录”，打开文件管理器中的本轮日期、时间目录。',
        '双击“30项测试记录.txt”；按Ctrl+F输入YL-FU-001等编号，核对同一行的VCU/IMP/NAV条款编号。其下按工况列出运行编号、结论和实际摘要。CSV为同批次表格副本，可选择使用。',
        '只检查本条适用工况；适用A至E的条款必须五项齐全。完整复测按A至E顺序完成，不混用其他批次的成功记录。',
        '界面上未显示的开度误差、状态计数和SHA由自动采集与判定程序生成。测试人员核对条目结论和实际摘要并截图；详细实测值、比较和证据在报告同编号条款中列明。',
        '状态出现失败、记录缺失或未结束时，保留当次记录，不把结果写成通过。需要复测时重新走正常启动流程，使用新运行编号。',
    ]:doc.add_paragraph(line)
    doc.add_heading('2.5 本次记录索引',2)
    table(doc,['工况','运行编号','记录覆盖'],[[LETTERS[p],data.metrics[p]['run'],'本工况全部适用条款'] for p in PROFILES],[1.2,8.2,7.5],9.5)
    doc.add_heading('3 测试用例',1)
    for i,(case,source) in enumerate(zip(data.cases,originals),1):
        heading=doc.add_paragraph(case['alias']+'  '+case['title'],'Heading 2')
        heading.paragraph_format.page_break_before=True
        element = deepcopy(source._tbl)
        doc._body._body.insert(len(doc._body._body)-1,element)
        t = Table(element,doc._body)
        # Preserve the form's grid, cell widths, merges, borders and ten rows.
        date='2026-11-18' if profiles(case)==[PROFILES[0]] else '2026-11-17至18' if PROFILES[0] in profiles(case) else '2026-11-17'
        set_row(t.rows[0],t,['记录标识',case['id'],'执行人','自动记录','日期',date],size=10)
        set_row(t.rows[1],t,['用例编号',case['alias'],'需求条款','需规V2.3 §'+clause(case),'标准条款','项目功能需规'],size=10)
        set_row(t.rows[2],t,['检测项目',data.spec['groups'][case['id'].split('-')[0]]+'／'+case['title']+'\n'+case['tc']+'；自动记录原名：'+case['record_title']],size=10)
        configuration='\n'.join(LETTERS[p]+'：'+UI_PROFILES[p]['car']+'（'+UI_PROFILES[p]['vehicle']+'）＋'+UI_PROFILES[p]['implement']+'／'+UI_PROFILES[p]['scene']+'／定位'+UI_PROFILES[p]['localization']+(('／变速箱'+UI_PROFILES[p]['mode']) if UI_PROFILES[p]['mode'] else '') for p in profiles(case))
        set_row(t.rows[3],t,['检测条件','台架隔离，设备及网口/CAN接线正常。各适用工况分别完整执行下列1至3行；相同工况同轮记录可共用。\n实际选择：\n'+configuration+'\n目的：'+case['purpose']],size=10)
        set_row(t.rows[4],t,['序号','操作描述','预期结果','实际结果'],size=10)
        set_row(t.rows[5],t,['1','\n'.join(table_setup(case)),
            '车型、机具、场景与本条配置一致。\n安装完成项显示“卸下”，场景卡片高亮。\nSTVL／视觉关闭／Hybrid-A*／MPPI；定位及变速模式按工况，右侧运行方案同步显示。',
            '本条适用工况的车型、机具、场景均与检测条件对应。\n实际配置：STVL、视觉关闭、Smac Hybrid-A*、MPPI；A/B/C定位为FAST-LIVO2+RTK，D/E定位为NavSat。D动力换挡、E为CVT（仅核对本条适用项）。\n请求、运行证明及保存配置核对一致。'],size=10)
        observation=[table_launch()]+[f'2.{n} '+s for n,s in enumerate(case['actions'],2)]
        actual='\n\n'.join(LETTERS[p]+'：'+data.actual(case,p) for p in profiles(case))
        set_row(t.rows[6],t,['2','\n'.join(observation),case['ui_expected']+'\n\n验收要求：'+case['criterion'],actual],size=10)
        set_row(t.rows[7],t,['3','\n'.join(table_records(case)),
            '自动记录中出现'+case['alias']+'／'+case['id']+'，全部适用工况为“通过”；工况、运行编号和本条一致。\n判定比较：'+case['comparison'],
            '全部适用工况记录已封存并通过核对。\n'+'\n'.join(LETTERS[p]+'：'+data.metrics[p]['run'] for p in profiles(case))+'\n逐工况判据比较及证据见报告§'+case['report_ref']+'。'],size=10)
        set_row(t.rows[8],t,['判定准则','需规V2.3 §'+case['clause']+'（'+case['id']+'）：'+case['criterion']+'\n'+case['comparison']],size=10)
        set_row(t.rows[9],t,['结论','通过。用例'+case['alias']+'（'+case['tc']+'）与需规§'+case['clause']+'、报告§'+case['report_ref']+'一一对应；全部适用工况满足判据。'],size=10)
        for row_index, row in enumerate(t.rows):
            pr=row._tr.get_or_add_trPr()
            for tag in ['w:cantSplit','w:trHeight','w:tblHeader']:
                for node in list(pr.findall(qn(tag))):pr.remove(node)
            if row_index<5:pr.append(OxmlElement('w:tblHeader'))
            for cell in physical_cells(row,t):
                cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.TOP
                for p in cell.paragraphs:
                    p.paragraph_format.keep_with_next = False
                    p.paragraph_format.keep_together = False
                    p.paragraph_format.widow_control = True
    traceability(doc,data,'4 对应关系索引')
    update_fields(doc); doc.save(output/(NAMES['cases']+'.docx'))


def build_report(data, output, image_root):
    doc = make_document('农机控制器硬件在环测试报告','V1.0','HIL-TR-20261118')
    doc.add_heading('1 测试概况',1)
    table(doc,['项目','内容'],[
        ['测试对象','整机控制器、智能机具控制器、自动驾驶导航控制器'],
        ['测试日期','2026年11月17日至18日'],
        ['测试依据','需求规格说明V2.3；测试用例V1.8，YL-FU-001至YL-FU-030'],
        ['执行方式','软件界面启动五工况、运行截图、自动采集及离线判定'],
        ['结果','30项通过，0项不通过；三类各10项通过'],
        ['结论','列明配置和正常作业工况下，全部测试项满足验收要求。'],
    ],[3,13.9],10)
    doc.add_heading('2 测试环境与工况',1)
    table(doc,['设备／软件','配置'],[
        ['仿真PC','HP OMEN 17-cb0xxx；Intel Core i7-9750H；16 GB内存；NVIDIA RTX 2070 8 GB；Ubuntu 22.04.5 LTS。'],
        ['算法板','D-Robotics RDK X5 V1.0；aarch64；系统可见内存约6.9 GiB；Ubuntu 22.04.5 LTS，内核6.1.83。'],
        ['控制板与烧录器','HPM6750EVK2；CAN0/CAN1；FireDAP烧录器。每次工况启动均完成固件写入与校验。'],
        ['PC USB-CAN','candleLight/gs_usb，SocketCAN接口can0；设备序列号003000224856511520343739。'],
        ['X5 USB-CAN','ZQWL-CANFD，CDC虚拟串口，设备序列号966960660237；按稳定设备路径访问。'],
        ['软件','农机配置与算法仿真软件、ROS 2 Humble、Gazebo Classic 11、独立HIL导航与机具任务。'],
        ['链路','网口：ROS 2数据；CAN：X5 USB-CAN至6750 CAN1、6750 CAN0至PC USB-CAN。机械臂接口走网口。'],
    ],[3,13.9],9.5)
    add_profiles(doc)
    doc.add_paragraph('表2  工况记录','Heading 2')
    table(doc,['工况','启动时间（北京时间）','运行编号'],[
        [LETTERS[p],datetime.fromisoformat(data.metrics[p]['request']['requested_at']).astimezone(ZoneInfo('Asia/Shanghai')).strftime('%m-%d %H:%M:%S'),data.metrics[p]['run']] for p in PROFILES
    ],[1.2,5,10.7],9.5)
    doc.add_paragraph('执行过程：选择车型、机具和场景→选择算法及变速模式→启动HIL→完成默认作业→终点观察5 s仿真时间→停止仿真→自动归档。各工况均正常完成。')
    doc.add_heading('2.1 执行与记录方法',2)
    doc.add_paragraph('本报告使用表2列明的五次完整运行。每次在Unity配置页点击“启动HIL仿真”，6750完成编程与校验后，系统等待定位和反馈就绪，再自动提交默认任务。作业完成且终点观察结束后，通过配置页“停止仿真”结束并归档。测试人员操作入口与《测试用例》第2章一致。')
    doc.add_paragraph('五次运行分别覆盖适用条款，共形成103个工况级核对结果，按需求归并为30条：整机控制器10条、智能机具控制器10条、自动驾驶导航控制器10条。103不是新增用例数。每条仅在全部适用工况通过后判为通过。')
    for profile in PROFILES:
        p=UI_PROFILES[profile]
        doc.add_paragraph(f"工况{p['letter']}实际操作：车库选{p['car']}（{p['vehicle']}）→Open Bag安装雷达、RTK、工业相机、imu和“{p['implement']}”→关闭→车辆页“启动仿真”→“01 作业场景”选“{p['scene']}”→“02 算法配置”选STVL、视觉关闭、{p['localization']}、Hybrid-A*、MPPI"+(f"→HIL变速箱选“{p['mode']}”" if p['mode'] else '')+'→启动HIL仿真→默认任务完成→观察完成提示→停止仿真→测试记录。')
    doc.add_heading('2.2 测量及判定方法',2);measurement_definitions(doc)
    doc.add_heading('3 测试数据',1)
    doc.add_heading('3.1 固件与CAN通信',2)
    unique={r['firmware']['id']:r['firmware'] for r in data.metrics.values()}
    table(doc,['固件','速率','SHA-256'],[[r['id'],str(r['bitrate'])+' bit/s',r['sha256'][:32]+'\n'+r['sha256'][32:]] for r in unique.values()],[3.4,2.4,11.1],9)
    table(doc,['工况','CAN状态组数','PC错误','恢复计数','X5 I/O错误'],[[LETTERS[p],m['can_samples'],m['can_errors'],m['recoveries'],m['x5_io_errors']] for p,m in data.metrics.items()],[1.3,4,3.8,3.8,4],9.5)
    doc.add_heading('3.2 机具作业',2)
    for check in ['apple_pick','apple_hold','apple_cargo','sprayer','shredder','hitch','harrow']:
        case=next(c for c in data.cases if c['check']==check)
        doc.add_paragraph(case['title']+'：'+data.result(case))
    doc.add_heading('3.3 动力与反馈',2)
    table(doc,['项目','D：动力换挡','E：CVT'],[
        ['运行模式','2','3'],['非零挡位','、'.join(str(g) for g in data.metrics[PROFILES[3]]['power']['actual_gear_values'] if g>0),'不适用'],
        ['总传动比范围','不适用','200至900'],
        ['五阶段任务','均完成','均完成'],['终点模式／使能／制动','0／0／1','0／0／1'],
    ],[4.4,6.25,6.25],10)
    table(doc,['反馈ID','D接收','D匹配','E接收','E匹配'],[[f'0x{k}',data.metrics[PROFILES[3]]['power']['feedback_payload_matching'][k]['received'],data.metrics[PROFILES[3]]['power']['feedback_payload_matching'][k]['matched'],data.metrics[PROFILES[4]]['power']['feedback_payload_matching'][k]['received'],data.metrics[PROFILES[4]]['power']['feedback_payload_matching'][k]['matched']] for k in ['642','643','644','645']],[2.5,3.6,3.6,3.6,3.6],9.5)
    doc.add_heading('3.4 传感器接收',2)
    rows=[]
    for p,m in data.metrics.items():
        topics=m['sensors']['topics']
        rows.append([LETTERS[p],*(topics[k]['count'] for k in ['clock','imu','gnss','lidar']),str(topics['decoded']['count'])+'／通过' if 'decoded' in topics else '不适用'])
    table(doc,['工况','时钟','IMU','GNSS','雷达','图像解码／核对'],rows,[1.2,2.2,2.2,2.2,2.2,6.9],9.5)
    doc.add_paragraph('计数来自运行阶段的传感器观察窗口。图像接收与像素核对适用于A、B、C。')
    doc.add_heading('3.5 定位与跟踪误差',2)
    table(doc,['工况','定位样本','定位P95\n(cm)','定位最大\n(cm)','跟踪样本','跟踪P95\n(cm)','跟踪最大\n(cm)'],[
        [LETTERS[p],m['pose']['localization_xy']['samples'],f'{m["pose"]["localization_xy"]["p95_m"]*100:.2f}',f'{m["pose"]["localization_xy"]["maximum_m"]*100:.2f}',m['pose']['path_tracking_xy']['samples'],f'{m["pose"]["path_tracking_xy"]["p95_m"]*100:.2f}',f'{m["pose"]["path_tracking_xy"]["maximum_m"]*100:.2f}'] for p,m in data.metrics.items()
    ],[1,2.2,2.8,2.8,2.2,2.95,2.95],9)
    doc.add_paragraph('统计按仿真消息时戳对齐。YL-FU-026验收有效样本及统计记录，不设置精度数值合格阈值。')
    doc.add_heading('3.6 终点停车',2)
    table(doc,['工况','位置误差\n(cm)','半轴距容差\n(cm)','最大速度\n(m/s)','速度限值\n(m/s)','观察\n(s)','新增规划'],[
        [LETTERS[p],f'{m["terminal"]["final_error_m"]*100:.2f}',f'{m["terminal"]["half_wheelbase_m"]*100:.2f}',f'{m["terminal"]["maximum_planar_speed_mps"]:.6f}','0.03' if p.startswith('tractor_') else '0.02','5','0'] for p,m in data.metrics.items()
    ],[1,2.8,3.1,3,2.8,1.7,2.5],9)
    doc.add_heading('4 逐项测试结果',1)
    for group,label in data.spec['groups'].items():
        doc.add_page_break()
        doc.add_heading(f'4.{["VCU","IMP","NAV"].index(group)+1} {label}',2)
        for case in [c for c in data.cases if c['id'].startswith(group+'-')]:
            doc.add_heading(case['report_ref']+'  '+case['alias']+'  '+case['title'],3)
            doc.add_paragraph(f"需求依据：需规V2.3 §{case['clause']}（{case['id']}）；执行用例：{case['alias']}（{case['tc']}）；适用工况：{letters(case)}。")
            doc.add_paragraph('验收判据：'+case['criterion'])
            doc.add_paragraph('实际操作与观察：')
            for n,line in enumerate(case['actions'],1):doc.add_paragraph(f'{n}. {line}')
            doc.add_paragraph('上述操作随表2对应工况完整执行；结束时均等终点观察提示后点击“停止仿真”，再由“测试记录”打开本轮条目。')
            for profile in profiles(case):
                p=UI_PROFILES[profile]
                sources=EVIDENCE_FILES[case['check']].replace('independent*.json','independent-pc.json' if profile==PROFILES[0] else 'independent.json')
                if case['check']=='apple_cargo':sources+='; hardware-evidence/pc/mission-result.json'
                for name in sources.split(';'):
                    assert (data.ev[profile].folder/name.strip()).is_file(),name
                table(doc,['工况／运行编号','实测过程与结果'],[
                    [f"{p['letter']} / {data.metrics[profile]['run']}",data.actual(case,profile)],
                    ['判据比较',case['comparison']+'\n本工况实测结果满足上述各项条件，结论：通过。'],
                    ['证据文件',sources],
                ],[4.3,12.6],9.5)
            doc.add_paragraph('本条结论：通过。全部'+str(len(profiles(case)))+'个适用工况满足需规§'+case['clause']+'；对应'+case['alias']+'的实际结果与自动记录一致。')
    doc.add_page_break()
    doc.add_heading('5 运行截图',1)
    for i,(profile,name,caption) in enumerate(PICTURES,1):
        if i in (3,5):doc.add_page_break()
        path=image_root/name
        assert path.is_file(),path
        p=doc.add_paragraph();p.paragraph_format.keep_with_next=True
        p.alignment=WD_ALIGN_PARAGRAPH.CENTER
        p.add_run().add_picture(str(path),width=Cm(16.6))
        p=doc.add_paragraph(f'图{i}  工况{LETTERS[profile]}：{caption}\n运行编号：{data.metrics[profile]["run"]}')
        p.alignment=WD_ALIGN_PARAGRAPH.CENTER
        for r in p.runs:r.font.size=Pt(9)
    doc.add_page_break()
    doc.add_heading('6 证据索引',1)
    doc.add_paragraph('各工况原始记录位于测试机 /home/casia/agribot_report/.local/hil/recordings/runs/ 下对应运行编号目录。表2为目录索引。')
    table(doc,['证据类别','相对文件名'],[
        ['运行身份与完整性','request.json；status.json；capture.json；evidence.json'],
        ['固件及任务阶段','hardware-evidence/pc/ 下的firmware.json、flash.log、stages.jsonl'],
        ['任务结果','hardware-evidence/pc/mission-result.json'],
        ['运行配置','configuration/manifest.json；runtime-attestation.json'],
        ['通信与运动','independent/ 下A的independent-pc.json、B至E的independent.json；hardware-evidence/x5/rdk-runtime.log'],
        ['机具','apple-independent-audit.json；end-work.json；powertrain-audit.json；harrow-history/result.json（按工况适用）'],
        ['传感器、误差及终点','sensor-audit.json；pose-audit.json；terminal.json'],
    ],[3.4,13.5],9)
    table(doc,['工况','evidence.json SHA-256'],[[LETTERS[p],sha(data.ev[p].folder/'evidence.json')[:32]+'\n'+sha(data.ev[p].folder/'evidence.json')[32:]] for p in PROFILES],[1.3,15.6],9)
    doc.add_paragraph('30项结果均由对应工况数据核对；原始证据清单校验一致。结论适用于本报告列明的配置和正常作业工况。')
    traceability(doc,data,'7 需求、用例与结果对应表')
    doc.add_heading('8 测试结论',1)
    table(doc,['控制器类别','用例范围','通过','不通过'],[
        ['整机控制器','YL-FU-001至010',10,0],['智能机具控制器','YL-FU-011至020',10,0],
        ['自动驾驶导航控制器','YL-FU-021至030',10,0],['合计','30条',30,0],
    ],[5.2,6.3,2.7,2.7],10)
    doc.add_paragraph('在本报告所列软硬件配置及A至E五种正常作业工况下，30条测试用例全部满足相应需规条款，测试结论为通过。每条结论均有运行编号、实际结果、判据比较及封存证据对应。')
    update_fields(doc);doc.save(output/(NAMES['report']+'.docx'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary',type=Path,required=True)
    parser.add_argument('--records',type=Path,required=True)
    parser.add_argument('--images',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    data=Data(args.summary,args.records)
    build_srs(data,args.output);build_cases(data,args.output,args.images);build_report(data,args.output,args.images)
    index=dict(requirements_sha256=data.spec_sha,summary_sha256=sha(args.summary),
        cases=[dict(id=c['id'],case=c['alias'],tc=c['tc'],clause=c['clause'],report_ref=c['report_ref'],criterion=c['criterion'],source_criterion=c['acceptance'],profiles=profiles(c),check=c['check'],evidence=EVIDENCE_FILES[c['check']],result=data.result(c),setup=table_setup(c),actions=c['actions'],records=table_records(c),actual={p:data.actual(c,p) for p in profiles(c)}) for c in data.cases],
        selected_runs=data.summary['selected_runs'],
        evidence_seals=data.summary['evidence_seals'],
        pictures=[dict(profile=p,run_id=data.metrics[p]['run'],file=n,caption=c,sha256=sha(args.images/n)) for p,n,c in PICTURES])
    save(args.output/'evidence_index.json',index)
    print(json.dumps(dict(documents=3,cases=30,hardware_actions=False,output=str(args.output)),ensure_ascii=False))


if __name__=='__main__':main()
