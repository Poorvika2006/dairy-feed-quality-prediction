import tensorflow as tf

print("TensorFlow version:", tf.__version__)

model = tf.keras.models.load_model("silage_mold_v1_trained.keras")

print("Mold model loaded successfully!")
print("Input shape:", model.input_shape)
print("Output shape:", model.output_shape)