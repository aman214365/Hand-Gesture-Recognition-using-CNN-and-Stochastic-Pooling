import tensorflow as tf
from tensorflow.keras import layers


@tf.keras.utils.register_keras_serializable(package="HandGesture")
class StochasticPooling2D(layers.Layer):
    """
    Stochastic pooling for NHWC feature maps.

    During training, one activation is sampled from each pooling window with
    probability proportional to its non-negative activation. During inference,
    the probability-weighted expected activation is returned.
    """
    def __init__(self, pool_size=(2, 2), strides=None, padding="valid", **kwargs):
        super().__init__(**kwargs)
        self.pool_size = tuple(pool_size)
        self.strides = tuple(strides or pool_size)
        self.padding = padding.lower()
        if self.padding not in ("valid", "same"):
            raise ValueError("padding must be 'valid' or 'same'")

    def call(self, inputs, training=None):
        k_h, k_w = self.pool_size
        s_h, s_w = self.strides

        patches = tf.image.extract_patches(
            images=inputs,
            sizes=[1, k_h, k_w, 1],
            strides=[1, s_h, s_w, 1],
            rates=[1, 1, 1, 1],
            padding=self.padding.upper(),
        )
        shape = tf.shape(patches)
        batch, out_h, out_w = shape[0], shape[1], shape[2]
        channels = tf.shape(inputs)[-1]
        window_area = k_h * k_w

        # [B, out_h, out_w, C, window_area]
        patches = tf.reshape(
            patches, [batch, out_h, out_w, channels, window_area]
        )
        weights = tf.nn.relu(patches)
        totals = tf.reduce_sum(weights, axis=-1, keepdims=True)
        probs = tf.where(
            totals > 0,
            weights / tf.maximum(totals, tf.keras.backend.epsilon()),
            tf.fill(tf.shape(weights), 1.0 / float(window_area)),
        )

        def sample():
            # Sample one position independently for every batch/window/channel.
            flat_probs = tf.reshape(probs, [-1, window_area])
            logits = tf.math.log(tf.maximum(flat_probs, 1e-8))
            chosen = tf.random.categorical(logits, num_samples=1, dtype=tf.int32)
            chosen = tf.squeeze(chosen, axis=-1)
            flat_values = tf.reshape(patches, [-1, window_area])
            selected = tf.gather(flat_values, chosen, axis=1, batch_dims=1)
            return tf.reshape(selected, [batch, out_h, out_w, channels])

        def expectation():
            return tf.reduce_sum(patches * probs, axis=-1)

        if training is None:
            training = False
        if isinstance(training, bool):
            output = sample() if training else expectation()
        else:
            output = tf.cond(tf.cast(training, tf.bool), sample, expectation)
        return output

    def compute_output_shape(self, input_shape):
        batch, height, width, channels = input_shape
        kh, kw = self.pool_size
        sh, sw = self.strides
        if self.padding == "same":
            out_h = None if height is None else (height + sh - 1) // sh
            out_w = None if width is None else (width + sw - 1) // sw
        else:
            out_h = None if height is None else (height - kh) // sh + 1
            out_w = None if width is None else (width - kw) // sw + 1
        return (batch, out_h, out_w, channels)

    def get_config(self):
        config = super().get_config()
        config.update({
            "pool_size": self.pool_size,
            "strides": self.strides,
            "padding": self.padding,
        })
        return config
