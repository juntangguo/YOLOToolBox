"""Use disposable image/label files to check pairing and collision handling."""
import importlib.util
import unittest
from pathlib import Path
from unittest.mock import patch

from tests.support import ROOT, temporary_directory


spec = importlib.util.spec_from_file_location('collect_img_xml', ROOT / 'scripts/02_collect_img_xml.py')
collector = importlib.util.module_from_spec(spec)
spec.loader.exec_module(collector)


class CollectorTests(unittest.TestCase):
    def collect(self, source, images, labels):
        with patch('builtins.print'):
            collector.collect_files(source, images, labels)

    def test_one_sided_collision_renames_both_files(self):
        with temporary_directory() as directory:
            root = Path(directory)
            source, images, labels = (root / name for name in ('source', 'images', 'labels'))
            for folder in (source, images, labels):
                folder.mkdir()
            (source / 'sample.jpg').write_bytes(b'new-image')
            (source / 'sample.xml').write_bytes(b'new-label')
            (images / 'sample.jpg').write_bytes(b'existing-image')
            self.collect(source, images, labels)
            self.assertEqual((images / 'sample.jpg').read_bytes(), b'existing-image')
            self.assertEqual((images / 'sample_1.jpg').read_bytes(), b'new-image')
            self.assertEqual((labels / 'sample_1.xml').read_bytes(), b'new-label')
            self.assertFalse((labels / 'sample.xml').exists())

    def test_nested_outputs_are_not_processed_again(self):
        with temporary_directory() as directory:
            source = Path(directory)
            inputs = source / 'input'
            inputs.mkdir()
            (inputs / 'sample.jpeg').write_bytes(b'image')
            (inputs / 'sample.xml').write_bytes(b'label')
            images, labels = source / 'images', source / 'labels'
            self.collect(source, images, labels)
            self.collect(source, images, labels)
            self.assertEqual([p.name for p in images.iterdir()], ['sample.jpeg'])
            self.assertEqual([p.name for p in labels.iterdir()], ['sample.xml'])

    def test_unpaired_or_ambiguous_files_are_left_in_place(self):
        with temporary_directory() as directory:
            source = Path(directory)
            for name in ('orphan.jpg', 'alone.xml', 'ambiguous.jpg', 'ambiguous.jpeg', 'ambiguous.xml'):
                (source / name).write_bytes(name.encode())
            self.collect(source, source / 'images', source / 'labels')
            self.assertEqual(len(list((source / 'images').iterdir())), 0)
            self.assertEqual(len(list((source / 'labels').iterdir())), 0)
            self.assertTrue((source / 'ambiguous.xml').exists())
            self.assertTrue((source / 'orphan.jpg').exists())

    def test_same_stem_in_different_directories_keeps_each_pair(self):
        with temporary_directory() as directory:
            source = Path(directory)
            for name in ('a', 'b'):
                folder = source / name
                folder.mkdir()
                (folder / 'sample.jpg').write_bytes(name.encode())
                (folder / 'sample.xml').write_bytes(name.encode())
            images, labels = source / 'images', source / 'labels'
            self.collect(source, images, labels)
            for stem in ('sample', 'sample_1'):
                self.assertEqual((images / f'{stem}.jpg').read_bytes(),
                                 (labels / f'{stem}.xml').read_bytes())

    def test_alternative_extension_and_case_collisions_are_respected(self):
        with temporary_directory() as directory:
            source = Path(directory)
            inputs = source / 'input'
            inputs.mkdir()
            (inputs / 'sample.jpg').write_bytes(b'image')
            (inputs / 'sample.xml').write_bytes(b'label')
            images, labels = source / 'images', source / 'labels'
            images.mkdir()
            (images / 'SAMPLE.JPEG').write_bytes(b'old')
            self.collect(source, images, labels)
            self.assertTrue((images / 'sample_1.jpg').exists())
            self.assertTrue((labels / 'sample_1.xml').exists())

    def test_label_move_failure_restores_source_image(self):
        with temporary_directory() as directory:
            source = Path(directory)
            image, label = source / 'sample.jpg', source / 'sample.xml'
            image.write_bytes(b'image')
            label.write_bytes(b'label')
            move = collector.shutil.move

            def fail_label(src, dst):
                if Path(src) == label:
                    raise OSError('cannot move label')
                return move(src, dst)

            with patch.object(collector.shutil, 'move', side_effect=fail_label):
                with self.assertRaises(OSError):
                    self.collect(source, source / 'images', source / 'labels')
            self.assertEqual(image.read_bytes(), b'image')
            self.assertEqual(label.read_bytes(), b'label')


if __name__ == '__main__':
    unittest.main()
