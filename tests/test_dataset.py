import unittest
from pathlib import Path

from tests.support import temporary_directory

import cv2
import numpy as np

from core.dataset import (LabelFormatError, read_txt_annotations, read_txt_objects,
                          read_objects, scan_folder)


class DetectionLabelsTests(unittest.TestCase):
    def setUp(self):
        self.context = temporary_directory()
        self.root = Path(self.context.__enter__())
        self.addCleanup(self.context.__exit__, None, None, None)

    def write_label(self, text):
        label = self.root / 'sample.txt'
        label.write_text(text, encoding='utf-8')
        return label

    def test_valid_detection_boxes_and_empty_background(self):
        label = self.write_label('\ufeff# comment\n0 0.5 0.4 0.2 0.4\n')
        objs = read_txt_objects(label, 100, 100, ['cat'])
        self.assertEqual([(o['name'], o['x1'], o['y1'], o['x2'], o['y2']) for o in objs],
                         [('cat', 40, 20, 60, 60)])
        self.assertEqual(read_txt_annotations(self.write_label('')), [])

    def test_other_tasks_and_invalid_coordinates_are_rejected(self):
        invalid = [
            '0 0.1 0.1 0.4 0.1 0.4 0.4 0.1 0.4',  # polygon / OBB
            '0 .5 .5 .2 .2 .1 .1 2',  # pose
            '0 .5 .5 .2',
            '0 .5 .5 0 .2',
            '0 .5 .5 -.2 .2',
            '0 1.5 .5 .2 .2',
            '0 .99 .5 .2 .2',
            '0 .5 .5 nan .2',
            '0 .5 inf .2 .2',
            '-1 .5 .5 .2 .2',
            '1.5 .5 .5 .2 .2',
            '1_0 .5 .5 .2 .2',
            '0 text .5 .2 .2',
        ]
        for row in invalid:
            with self.subTest(row=row):
                label = self.write_label('0 .5 .5 .2 .2\n' + row + '\n')
                with self.assertRaises(LabelFormatError):
                    read_txt_annotations(label)
                with self.assertRaises(LabelFormatError):
                    read_txt_objects(label, 100, 100)

    def test_six_decimal_boundary_rounding_is_accepted(self):
        label = self.write_label('0 0.333333 0.5 0.666667 1\n')
        self.assertEqual(len(read_txt_objects(label, 100, 100)), 1)

    def test_scan_and_preview_reject_whole_bad_file_consistently(self):
        image = cv2.imencode('.png', np.zeros((100, 100, 3), np.uint8))[1].tobytes()
        for name, label in (('valid', '0 .5 .5 .2 .2\n'),
                            ('invalid', '0 .5 .5 .2 .2\n0 .5 .5 0 .2\n'),
                            ('background', '')):
            (self.root / f'{name}.png').write_bytes(image)
            (self.root / f'{name}.txt').write_text(label)
        samples, stats, class_stats = scan_folder(self.root, ['cat'])
        self.assertEqual(stats['objs'], 1)
        self.assertEqual(stats['empty_label'], 1)
        self.assertEqual(stats['invalid_label'], 1)
        self.assertEqual(class_stats, [('cat', 1, 1)])
        for sample in samples:
            img, objects = read_objects(sample, ['cat'])
            self.assertIsNotNone(img)
            self.assertEqual(sample['n'], len(objects))
            if sample['img'].stem == 'invalid':
                self.assertTrue(sample['label_error'])

    def test_bad_xml_does_not_stop_scan_or_return_partial_objects(self):
        image = cv2.imencode('.png', np.zeros((100, 100, 3), np.uint8))[1].tobytes()
        (self.root / 'sample.png').write_bytes(image)
        (self.root / 'sample.xml').write_text('<annotation><object><name>cat</name></object></annotation>')
        samples, stats, _ = scan_folder(self.root)
        self.assertEqual(stats['invalid_label'], 1)
        self.assertEqual(stats['empty_label'], 0)
        self.assertEqual(stats['objs'], 0)
        self.assertTrue(samples[0]['label_error'])
        self.assertEqual(read_objects(samples[0])[1], [])

    def test_unicode_image_path_can_be_previewed(self):
        image = self.root / '\u4e2d\u6587\u76ee\u5f55' / '\u56fe\u7247.png'
        image.parent.mkdir()
        image.write_bytes(cv2.imencode('.png', np.zeros((10, 10, 3), np.uint8))[1].tobytes())
        sample = dict(img=image, label=None, fmt=None)
        self.assertIsNotNone(read_objects(sample)[0])


if __name__ == '__main__':
    unittest.main()
