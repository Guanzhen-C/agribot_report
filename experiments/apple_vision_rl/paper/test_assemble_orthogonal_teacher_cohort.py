from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .assemble_orthogonal_teacher_cohort import cohort, recovery
from .joint_stations import read, save


class TeacherCohortTest(unittest.TestCase):
    def build(self, root, exclude=()):
        manifest = root/"manifest.json"
        save(manifest,{"rows":[dict(site=f"background_{i}",tree=i,split="train") for i in range(3)]})
        selections = []
        for i in range(3):
            archive = root/str(i)
            row = dict(key=f"verified_{i}",site=f"background_{i}",tree=i,park=[0,0,0],reference=f"source_{i}")
            path = archive/"trials"/row["key"]
            path.mkdir(parents=True)
            save(archive/"protocol.json",dict(source="orchard",schema="trial",bench="bench",fixture="fix",
                tasks=[row],inputs={},excluded=list(exclude) if i==2 else []))
            save(path/"verified_stow_to_tray.json",row|dict(schema=recovery.base.visited.stock.SCHEMA,
                tray_witnesses=list(range(5)),signed={}))
            selections.append((archive,row["key"]))
        return manifest,selections

    def test_combines_hash_pinned_sources_without_copying_episodes(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            manifest,picks = self.build(root,exclude=[55])
            target = root/"cohort"
            self.assertEqual(cohort(target,picks,manifest),["background_0","background_1","background_2"])
            self.assertEqual(read(target/"protocol.json")["excluded"],[55])
            for archive,key in picks:
                self.assertEqual((target/"trials"/key).resolve(),archive/"trials"/key)

    def test_respects_prior_reserved_trees_even_when_later_archive_lists_them(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            manifest,picks = self.build(root,exclude=[0])
            target = root/"cohort"
            with self.assertRaisesRegex(ValueError,"reserved sets"):
                cohort(target,picks,manifest)
            self.assertFalse(target.exists())
