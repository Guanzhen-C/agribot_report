"""The accelerated screen changes scheduling, not the original fruit list."""

import pytest

from .full_orchard_arm_census import DOMAINS, pending, slot_config
from .full_orchard_arm_preflight import SCHEMA as ARM
from .full_orchard_coverage import SCHEMA as COVERAGE
from .full_orchard_dataset import SCHEMA as LEDGER


def test_census_shards_disjoint_unchecked_sites_without_losing_any_from_roster():
    rows = [dict(site=f"a{i}",tree=i//2,parks=[dict(arc_m=float(i))] if i!=7 else []) for i in range(15)]
    coverage = dict(schema=COVERAGE,rows=rows)
    dataset = dict(schema=LEDGER,sites={r["site"]:dict(tree=r["tree"],full_route=[1] if i==2 else [])
                                     for i,r in enumerate(rows)})
    reports = [dict(schema=ARM,results=[rows[1],rows[3],rows[7]])]
    shards = [pending(coverage,dataset,reports,k) for k in range(len(DOMAINS))]
    joined = [s for shard in shards for s in shard]
    assert len(joined)==len(set(joined))
    assert set(joined)=={r["site"] for i,r in enumerate(rows) if i not in (1,2,3,7)}
    with pytest.raises(ValueError,match="different orchard identity"):
        pending(coverage,dataset,[dict(schema=ARM,results=[rows[0]|dict(tree=99)])],0)


def test_preflight_slots_are_loopback_only_and_distinct_from_tracking():
    assert len(set(DOMAINS))==len(DOMAINS) and not set(DOMAINS)&{37,94,98,99}
    for k in range(len(DOMAINS)):
        config = slot_config(k)
        assert config["ROS_DOMAIN_ID"]==str(DOMAINS[k])
        assert config["ROS_LOCALHOST_ONLY"]=="1"
        assert f'id="{DOMAINS[k]}"' in config["CYCLONEDDS_URI"]
