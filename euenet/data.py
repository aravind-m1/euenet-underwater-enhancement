"""UIEB data loading utilities."""

import os
import tensorflow as tf

AUTOTUNE = tf.data.AUTOTUNE


def parse_image(inp_path, gt_path):
    inp = tf.io.read_file(inp_path)
    gt = tf.io.read_file(gt_path)
    inp = tf.image.decode_jpeg(inp, channels=3)
    gt = tf.image.decode_jpeg(gt, channels=3)
    inp = tf.image.resize(inp, [256, 256])
    gt = tf.image.resize(gt, [256, 256])
    inp = tf.cast(inp, tf.float32) / 255.0
    gt = tf.cast(gt, tf.float32) / 255.0
    return inp, gt


def tf_augment(inp, gt):
    if tf.random.uniform([]) > 0.5:
        inp = tf.image.flip_left_right(inp)
        gt = tf.image.flip_left_right(gt)
    if tf.random.uniform([]) > 0.5:
        inp = tf.image.flip_up_down(inp)
        gt = tf.image.flip_up_down(gt)
    inp = tf.image.random_brightness(inp, 0.1)
    inp = tf.image.random_contrast(inp, 0.8, 1.2)
    return inp, gt


def make_dataset(input_dir, gt_dir, batch_size=8, training=True):
    input_paths = sorted(os.path.join(input_dir, f) for f in os.listdir(input_dir))
    gt_paths = sorted(os.path.join(gt_dir, f) for f in os.listdir(gt_dir))
    ds = tf.data.Dataset.from_tensor_slices((input_paths, gt_paths))
    ds = ds.map(parse_image, num_parallel_calls=AUTOTUNE)
    if training:
        ds = ds.map(tf_augment, num_parallel_calls=AUTOTUNE)
        ds = ds.shuffle(buffer_size=min(2000, len(input_paths)))
    return ds.batch(batch_size).prefetch(AUTOTUNE)
