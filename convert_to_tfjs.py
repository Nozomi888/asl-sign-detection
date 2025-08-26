import tensorflow as tf
import tensorflowjs as tfjs

model = tf.keras.models.load_model("C:/Users/praty/OneDrive/Desktop/handsign/Model/keras_model.h5")


# 2. Convert and save it to TensorFlow.js format
tfjs.converters.save_keras_model(model, 'tfjs_model')

print("Model successfully converted and saved to 'tfjs_model' folder.")
