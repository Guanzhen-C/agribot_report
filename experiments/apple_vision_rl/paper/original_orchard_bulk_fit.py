"""Fine-tune ordinary SmolVLA on more verified demonstrations from the installed orchard."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import time

import numpy as np

from task_vla_wire import ALLOWED, ANNOTATED_CAPTURE_SCHEMA, CAPTURE_SCHEMA, Action, SCHEMA as STATE_SCHEMA
from . import native_orchard_transfer as native
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


SCHEMA = "native-orchard-standard-bulk-imitation-v173"
ROLES = ("seven_demo_replay","expanded_native")
HELD_OUT = "harvest_apple_6"
STEPS, SEED, LR = 256,27136,2e-5


def execution_record(events, labels):
    executed = [(e["step"], Action[e["action"]]) for e in events if e["event"]=="task_action_executed"]
    if executed:
        return "explicit" if executed==list(enumerate(labels)) else None
    # Before action receipts existed, the simulator logged each command and its physical completion.
    observed = [(i,e) for i,e in enumerate(events) if e["event"]=="task_policy_step"]
    if [(e["step"],Action[e["action"]]) for _,e in observed]!=list(enumerate(labels)):
        return None
    evidence = {Action.SELECT_LEFT:"vla_target_selected", Action.SELECT_RIGHT:"vla_target_selected",
                Action.CLOSE:"stem_contacts_confirmed", Action.DETACH:"stem_detached_from_tree",
                Action.RELEASE:"fruit_deposited", Action.STOW:"arm_stowed", Action.FINISH:"vla_task_completed"}
    for j,(i,e) in enumerate(observed):
        stop = observed[j+1][0] if j+1<len(observed) else len(events)
        action = Action[e["action"]]
        marker = evidence.get(action,"motion_execution_completed")
        if (not e.get("accepted") or action not in ALLOWED.get(e.get("guard_state"),()) or
                not any(x["event"]==marker for x in events[i+1:stop])):
            return None
    return "legacy_physical_events"


class Corpus:
    def __init__(self, catalog):
        table = read(catalog)
        self.source = Path(table["source"])
        self.sites = {e["site"]:e for e in table["sites"]}
        self.world = native.world(self.source/"world.sdf")
        self.trees = native.structure(self.world.find("model[@name='orchard_geometry']"))
        self.old_models = {e.get("name") for e in self.world.findall("model")}
        self.entries, self.rejected, self.files = {},[],[catalog,self.source/"world.sdf"]

    def add(self, record, group):
        path = Path(record).resolve()
        if path in self.entries:
            row = self.entries[path]
            if group!=row["group"]:
                row["sources"].append(group)
            return row
        trial = path.parents[1]
        mission,harvest,scene = trial/"mission.json",trial/"harvest.json",trial/"scene/world.sdf"
        try:
            m,h = read(mission),read(harvest)
            live = native.world(scene)
            with np.load(path,allow_pickle=False) as z:
                site = str(z["selected_site" if "selected_site" in z else "selected"].item())
                model = str(z["selected"].item())
                schema = str(z["view_schema"].item())
                labels = list(map(int,z["actions"]))
                if site == HELD_OUT:
                    raise ValueError("reserved evaluation fruit")
                if schema not in (CAPTURE_SCHEMA,ANNOTATED_CAPTURE_SCHEMA) or len(z["views"])!=len(labels):
                    raise ValueError("incompatible whole-task recording")
            location = self.sites[site]
            manifest = m["manifest"]
            original = native.structure(live.find("model[@name='orchard_geometry']"))
            if manifest.get("source_world")!=native.WORLD or original!=self.trees:
                raise ValueError("different tree/ground geometry")
            sites = manifest.get("training_fruit_sites",{})
            if sites.get(model,model)!=site:
                raise ValueError("wrong original fruit identity")
            for item in live.findall("model"):
                name = item.get("name")
                if name in self.old_models or name in ("hil_ackermann","apple_video_spectator"):
                    continue
                if name not in sites or sites[name] not in self.sites:
                    raise ValueError("scene contains an additional unregistered model")
                coordinates = list(map(float,item.findtext("pose").split()))
                if not np.allclose(coordinates,self.sites[sites[name]]["socket_pose"],rtol=0,atol=1e-7):
                    raise ValueError("a promoted apple moved away from its installed position")
            if m["status"]!="demonstration_captured" or m["harvested"]!=[model] or h["harvested"]!=[model]:
                raise ValueError("did not complete the intended fruit's full trajectory")
            events = h["events"]
            touch = native.event(events,"stem_contacts_confirmed",model=model)
            deposit = native.event(events,"fruit_deposited",model=model)
            end = native.event(events,"vla_task_completed",model=model,scripted_demonstration=True)
            if (not touch["sim_time"]<deposit["sim_time"]<end["sim_time"] or
                    any(not any(f"{model}::fruit::grasp_stem" in pair for _,pair in touch["contacts"][str(i)])
                        for i in (1,2))):
                raise ValueError("no actual two-pad contact followed by delivery")
            execution = execution_record(events,labels)
            if not execution or not labels or labels[-1]!=Action.FINISH:
                raise ValueError("labels not matched to live actions through stow")
            row = dict(path=str(path),group=group,sources=[group],site=site,tree=location["tree"],
                       schema=schema,actions=labels,execution=execution,base=manifest.get("park"),
                       camera=manifest.get("task_overview_pose"))
            self.entries[path] = row
            self.files.extend((path,mission,harvest,scene))
            return row
        except (OSError,AttributeError,KeyError,ValueError) as e:
            self.rejected.append(dict(path=str(path),group=group,error=str(e)))
            return None


def stock_records(receipt):
    note = read(receipt)
    require_hashes(note["inputs"])
    if any(row["status"]=="pending" for row in note["rows"]):
        raise ValueError("Freeze from a finished capture roster, not a changing batch")
    return [r["data"] for r in note["rows"] if r["status"]=="verified"]


def schedule(pool, seed, steps):
    actions = defaultdict(lambda:defaultdict(list))
    for i,row in enumerate(pool):
        for k,a in enumerate(row["actions"]):
            actions[a][row["tree"]].append([i,k])
    if set(actions)!=set(Action):
        raise ValueError("Preserve all original discrete actions, including both target commands")
    rng = np.random.default_rng(seed)
    for i in range(steps):
        labels = [(4*i+j)%len(Action) for j in range(4)]
        indices = []
        for a in labels:
            choices = actions[a]
            trees = sorted(choices)
            q,r = rng.random(2)
            pool_ = choices[trees[int(q*len(trees))]]
            indices.append(pool_[int(r*len(pool_))])
        yield dict(step=i+1,labels=labels,indices=indices)


def freeze(out,catalog,archive,adapter,stock,pairs,raw):
    corpus = Corpus(catalog)
    original, old = read(adapter.parent/"adaptation.json"),read(archive)
    small = [corpus.add(native.REPO/path,"legacy_train") for path in original["train"]]
    regressions = [corpus.add(native.REPO/path,"legacy_regression") for path in original["holdout"]]
    if (len(small)!=7 or not all(small) or not all(regressions) or original["view_schema"]!=STATE_SCHEMA):
        raise ValueError(f"The original complete VLA fit must be reproduced: {corpus.rejected[:8]}")
    broad = {r["path"]:r for r in small}
    for fold in ("old_train","train"):
        for item in old[fold]:
            row = corpus.add(item["path"],"original_archive")
            if row:
                broad[row["path"]]=row
    for p in stock_records(stock):
        r = corpus.add(p,"new_stock_teacher")
        if r:
            broad[r["path"]]=r
    pbank,rbank = read(pairs),read(raw)
    require_hashes(pbank["inputs"]|rbank["inputs"])
    regressions_park = []
    for item in pbank["cases"]:
        if item["status"]!="verified":
            continue
        split = item["job"]["split"]
        row = corpus.add(item["data"],"new_station_teacher" if split=="train" else "park_regression")
        if row:
            if split=="train":
                broad[row["path"]]=row
            else:
                regressions_park.append(row)
    for item in rbank["rows"]:
        if item["split"]!="train" or not item["verified"]:
            continue
        note = raw.parent/"episodes"/item["job"]["id"]/"result.json"
        row = corpus.add(read(note)["data"],"new_raw_teacher")
        if row:
            broad[row["path"]]=row
    if len(broad)<35 or len({r["tree"] for r in broad.values()})<8:
        raise ValueError("The expanded set must contain substantial actual original orchard coverage")
    tree_set = {r["tree"] for r in broad.values()}
    unseen = []
    for item in old["old_cal"]+[r["path"] for r in old["calibration"]]:
        row = corpus.add(item,"archive_test")
        if row and row["tree"] not in tree_set:
            unseen.append(row)
    if not unseen or any(e["path"] in broad for e in (*regressions,*regressions_park,*unseen)):
        raise ValueError("Keep evaluation scenes independent of fitting")
    out.mkdir(parents=True,exist_ok=False)
    weights = {"seven_demo_replay":small,"expanded_native":list(broad.values())}
    schedule_file = out/"schedule.json"
    save(schedule_file,{role:list(schedule(rows,SEED,STEPS)) for role,rows in weights.items()})
    lock = fingerprints([*corpus.files,archive,adapter,adapter.parent/"adaptation.json",stock,pairs,raw,
           schedule_file,Path(__file__),Path(__file__).resolve().parents[1]/"task_vla_policy.py"])
    receipt = out/"protocol.json"
    save(receipt,dict(schema=SCHEMA,inputs=lock,init=str(adapter),source=str(corpus.source),catalog=str(catalog),
         training=weights,native_regression=regressions,park_regression=regressions_park,tree_test=unseen,
         rejected=corpus.rejected,steps=STEPS,seed=SEED,lr=LR,held_out=HELD_OUT,
         scope="Same native V3 observations, imitation loss and action guard. Only original-geometry complete "
               "demonstrations differ by arm; the expanded arm includes annotated and paired captures, and may "
               "also differ in view/parking diversity. Apple 6 is not an optimizer or selection target."))
    save(out/"seal.json",dict(inputs=fingerprints([receipt])))
    print(json.dumps(dict(train={k:len(v) for k,v in weights.items()},trees=len(tree_set),
                          reserve=[r["tree"] for r in unseen],rejected=corpus.rejected)),flush=True)


def plan(out):
    require_hashes(read(out/"seal.json")["inputs"])
    source = read(out/"protocol.json")
    if source["schema"]!=SCHEMA or source["held_out"]!=HELD_OUT:
        raise ValueError("The exact blind acquisition policy must be sealed")
    require_hashes(source["inputs"])
    return source


def fit(out, device):
    import torch
    from lerobot.utils.constants import ACTION
    from safetensors.torch import save_file
    from task_vla_policy import flow_losses,model_for,read_episode
    from vla_policy import BASE_REVISION

    p = plan(out)
    torch.set_num_threads(2)
    model = model_for(device,STATE_SCHEMA)
    data = {r["path"]:read_episode(Path(r["path"]),STATE_SCHEMA,True)
            for r in p["training"]["expanded_native"]}
    batches = read(out/"schedule.json")
    fitted = {}
    for role in ROLES:
        torch.manual_seed(p["seed"])
        model.restore(Path(p["init"]))
        model.policy.train()
        optimizer = torch.optim.AdamW(model.weights.values(),lr=p["lr"],fused=model.device.type=="cuda")
        set_ = p["training"][role]
        steps = batches[role]
        if steps!=list(schedule(set_,p["seed"],p["steps"])):
            raise ValueError("The exposure schedule differs from its registration")
        reader = [data[r["path"]] for r in set_]
        modes,seen = [],Counter()
        started = time.monotonic()
        for b in steps:
            x,s,y,t = zip(*[(reader[i][0][j],reader[i][1][j],int(reader[i][2][j]),reader[i][3][j])
                             for i,j in b["indices"]],strict=True)
            if list(y)!=b["labels"]:
                raise ValueError("Unequal label schedules invalidate the adaptation comparison")
            batch = model.batch(np.stack(x),np.stack(s),list(t))
            target = torch.as_tensor(y,dtype=torch.long,device=model.device)
            batch[ACTION] = torch.nn.functional.one_hot(target,len(Action)).float().unsqueeze(1)*2.-1.
            optimizer.zero_grad(set_to_none=True)
            with model.autocast():
                loss,_ = flow_losses(model.policy,batch,False)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite standard SmolVLA loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.weights.values(),5.)
            optimizer.step()
            seen.update(set_[i]["path"] for i,_ in b["indices"])
            if b["step"]%64==0:
                stmt = dict(step=b["step"],loss=float(loss.detach()),elapsed=time.monotonic()-started)
                modes.append(stmt)
                print(json.dumps(dict(role=role,**stmt)),flush=True)
        file = out/(role+".safetensors")
        save_file({k:v.detach().to(dtype=torch.bfloat16,device="cpu").contiguous() for k,v in model.weights.items()},
                  file,metadata=dict(base_revision=BASE_REVISION,view_schema=STATE_SCHEMA,
                       supports_annotated_target=str(any(r["schema"]==ANNOTATED_CAPTURE_SCHEMA for r in set_)).lower()))
        fitted[role] = dict(path=str(file),exposures=dict(seen),trace=modes)
    save(out/"frozen_adapters.json",dict(adapters=fitted,inputs=fingerprints([out/"protocol.json",out/"seal.json",
         *(Path(x["path"]) for x in fitted.values())])))


def evaluate(out, device):
    import torch
    from task_vla_policy import model_for,read_episode
    from vla_policy import MIN_MARGIN,verdict

    p,outputs = plan(out),read(out/"frozen_adapters.json")
    require_hashes(outputs["inputs"])
    torch.set_num_threads(2)
    model = model_for(device,STATE_SCHEMA)
    variants = {"frozen":p["init"]}|{role:data["path"] for role,data in outputs["adapters"].items()}
    receipts = {}
    for role,checkpoint in variants.items():
        model.restore(Path(checkpoint))
        groups = {}
        for group in ("native_regression","park_regression","tree_test"):
            trials = []
            for row in p[group]:
                x,state,y,text = read_episode(Path(row["path"]),STATE_SCHEMA,True)
                measured = []
                for i in range(0,len(y),4):
                    end = i+4
                    scores = model.scores(x[i:end],state[i:end],text[i:end])
                    for label,v in zip(y[i:end],scores,strict=True):
                        k,margin = verdict(v,len(Action))
                        measured.append(dict(wanted=Action(int(label)).name,proposal=Action(k).name,
                             correct=bool(k==label and margin>=MIN_MARGIN),margin=float(margin),
                             advantage=float(v[Action.ADVANCE]-v[Action.CLOSE])))
                trials.append(dict(site=row["site"],tree=row["tree"],path=row["path"],predictions=measured,
                                   complete=all(r["correct"] for r in measured)))
            groups[group] = dict(trials=trials,passed=sum(t["complete"] for t in trials),
                   correct=sum(r["correct"] for t in trials for r in t["predictions"]),
                   total=sum(len(t["predictions"]) for t in trials))
        receipts[role] = groups
        print(json.dumps(dict(role=role,group={k:{n:v[n] for n in ("passed","correct","total")} for k,v in groups.items()})),flush=True)
    primary = receipts["expanded_native"]
    base = receipts["frozen"]
    permits = (primary["native_regression"]["correct"]>=base["native_regression"]["correct"] and
               primary["park_regression"]["correct"]>=base["park_regression"]["correct"])
    save(out/"verified_standard_bulk.json",dict(schema=SCHEMA,variants=variants,groups=receipts,
               diagnostic_adapter=variants["expanded_native"] if permits else None,
               inputs=p["inputs"]|outputs["inputs"]|fingerprints([out/"frozen_adapters.json"]),
               scope="Choose the predeclared larger-corpus diagnostic only if native regressions are preserved. "
                     "No target-6 observations have been read. The tree archive is an offline test, not a live pick."))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("freeze","fit","evaluate"))
    for key in ("output","catalog","archive","adapter","stock","pairs","raw"):
        parser.add_argument("--"+key,type=lambda x:Path(x).resolve(),required=key=="output")
    parser.add_argument("--device",default="cuda")
    a = parser.parse_args()
    if a.mode=="freeze":
        freeze(a.output,a.catalog,a.archive,a.adapter,a.stock,a.pairs,a.raw)
    elif a.mode=="fit":
        fit(a.output,a.device)
    else:
        evaluate(a.output,a.device)
