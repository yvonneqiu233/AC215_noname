"""Cloud input safety and integrity helpers; no cloud calls or training."""
import io
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cloud_train import extract_bundle, parse_gcs
from vertex_job import job_spec


class CloudBundleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def archive(self, name, symbolic=False):
        path = self.root / 'input.tar'
        with tarfile.open(path, 'w') as archive:
            member = tarfile.TarInfo(name)
            if symbolic:
                member.type = tarfile.SYMTYPE
                member.linkname = '/tmp/outside'
                archive.addfile(member)
            else:
                member.size = 4
                archive.addfile(member, io.BytesIO(b'data'))
        return path

    def test_regular_files_extract_without_changing_content(self):
        extract_bundle(self.archive('raw/class/image.jpg'), self.root / 'unpacked')
        self.assertEqual((self.root / 'unpacked/raw/class/image.jpg').read_bytes(), b'data')

    def test_path_traversal_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'escapes'):
            extract_bundle(self.archive('../outside'), self.root / 'unpacked')
        self.assertFalse((self.root / 'outside').exists())

    def test_symlinks_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'links'):
            extract_bundle(self.archive('raw/link', symbolic=True), self.root / 'unpacked')

    def test_gcs_requires_bucket_and_prefix(self):
        self.assertEqual(parse_gcs('gs://example/runs/model/'), ('example', 'runs/model'))
        for uri in ['https://example/file', 'gs:///file', 'gs://example/']:
            with self.assertRaises(ValueError):
                parse_gcs(uri)

    def test_job_is_bounded_and_does_not_embed_a_secret_value(self):
        spec = job_spec('us-central1-docker.pkg.dev/p/r/image@sha256:' + 'a'*64,
                        'trainer@p.iam.gserviceaccount.com', 'gs://input/data.tar',
                        'b'*64, 'gs://output/run', 'model-v1', 'team', 'project',
                        'projects/p/secrets/wandb/versions/1')
        self.assertEqual(spec['scheduling']['timeout'], '3600s')
        worker = spec['workerPoolSpecs'][0]
        self.assertEqual(worker['replicaCount'], '1')
        self.assertNotIn('acceleratorType', worker['machineSpec'])
        self.assertNotIn('env', worker['containerSpec'])
        with self.assertRaisesRegex(ValueError, 'immutable'):
            job_spec('image:latest', 'sa', 'gs://a/x', 'b'*64, 'gs://b/x',
                     'v', 'team', 'project', 'secret')
