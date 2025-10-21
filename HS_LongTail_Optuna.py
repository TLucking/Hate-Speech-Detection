import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, precision_recall_fscore_support
from transformers import RobertaTokenizer, TFRobertaForSequenceClassification
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam
import seaborn as sns
import matplotlib.pyplot as plt

# Check for GPU availability
print("Num GPUs Available: ", len(tf.config.list_physical_devices('GPU')))
if len(tf.config.list_physical_devices('GPU')) > 0:
    print("Using GPU")
else:
    print("No GPU found, using CPU")

# Load dataset
data_path = 'C:/Personnel/EPFL/DeepLearning/project_hatspeech/data/labeled_data.csv'
data = pd.read_csv(data_path)

# Display the first few rows to inspect the column names
print(data.head())

# Assuming the correct column names are 'tweet' for text and 'class' for labels
data = data[['tweet', 'class']]

# Combine 'Not Hate Speech' and 'Offensive' into a single 'Non-Hate Speech' category
def combine_classes(cls):
    if cls == 2:
        return 1  # 1 represents 'Hate Speech'
    else:
        return 0  # 0 represents 'Non-Hate Speech'

data['class'] = data['class'].apply(combine_classes)

# Preprocess text data
def preprocess_text(text):
    text = ''.join([char for char in text if char.isalnum() or char.isspace()])
    return text.lower()

data['tweet'] = data['tweet'].apply(preprocess_text)

# Split data into train and test sets with stratification to maintain class distribution
train_data, test_data = train_test_split(data, test_size=0.2, random_state=50, stratify=data['class'])

# Check class distribution in training and test data
print("Training data class distribution:")
print(train_data['class'].value_counts())
print("Test data class distribution:")
print(test_data['class'].value_counts())

# Tokenization and Data Preparation
def tokenize_data(data, tokenizer, max_length=128):
    return tokenizer(
        data['tweet'].tolist(),
        max_length=max_length,
        padding='max_length',
        truncation=True,
        return_tensors='tf'
    )

# Tokenize with RoBERTa tokenizer
tokenizer_roberta = RobertaTokenizer.from_pretrained('roberta-base')
train_encodings_roberta = tokenize_data(train_data, tokenizer_roberta)
test_encodings_roberta = tokenize_data(test_data, tokenizer_roberta)

# Convert to TensorFlow datasets
train_dataset_roberta = tf.data.Dataset.from_tensor_slices((
    dict(train_encodings_roberta),
    train_data['class'].values
)).shuffle(100).batch(32)

test_dataset_roberta = tf.data.Dataset.from_tensor_slices((
    dict(test_encodings_roberta),
    test_data['class'].values
)).batch(32)

# Define Focal Loss with class weights
class FocalLoss(tf.keras.losses.Loss):
    def __init__(self, gamma=2., alpha=0.25, class_weights=None, **kwargs):
        super(FocalLoss, self).__init__(**kwargs)
        self.gamma = gamma
        self.alpha = alpha
        self.class_weights = class_weights

    def call(self, y_true, y_pred):
        y_true = tf.cast(y_true, tf.int64)
        y_pred = tf.cast(y_pred, tf.float32)

        y_true_one_hot = tf.one_hot(y_true, depth=tf.shape(y_pred)[-1])
        cross_entropy = tf.nn.softmax_cross_entropy_with_logits(labels=y_true_one_hot, logits=y_pred)
        probs = tf.nn.softmax(y_pred)

        probs_t = tf.reduce_sum(y_true_one_hot * probs, axis=-1)
        alpha_t = self.alpha * y_true_one_hot + (1 - self.alpha) * (1 - y_true_one_hot)
        focal_weight = tf.pow(1 - probs_t, self.gamma)

        # Apply class weights if provided
        if self.class_weights is not None:
            weights = tf.reduce_sum(self.class_weights * y_true_one_hot, axis=-1)
            focal_weight = weights * focal_weight

        # Ensure focal_weight has the same shape as cross_entropy
        focal_weight = tf.expand_dims(focal_weight, axis=-1)

        loss = focal_weight * cross_entropy
        return tf.reduce_mean(loss)

# Compute class weights based on the class distribution in training data
class_weights = train_data['class'].value_counts().max() / train_data['class'].value_counts()
class_weights = class_weights.to_list()
class_weights = tf.constant(class_weights, dtype=tf.float32)
print("Class weights:", class_weights)

def objective(trial):
    # Suggest values for gamma and alpha
    gamma = trial.suggest_float('gamma', 0.0, 5.0)
    alpha = trial.suggest_float('alpha', 0.0, 1.0)

    # Define the Focal Loss with the suggested gamma and alpha
    loss_fn = FocalLoss(gamma=gamma, alpha=alpha, class_weights=class_weights)

    # Initialize the model
    model = TFRobertaForSequenceClassification.from_pretrained('roberta-base', num_labels=2)

    # Compile the model
    optimizer = Adam(learning_rate=1e-5)
    model.compile(optimizer=optimizer, loss=loss_fn, metrics=[tf.keras.metrics.SparseCategoricalAccuracy('accuracy')])

    # Early stopping callback
    early_stopping = EarlyStopping(monitor='val_loss', patience=2, restore_best_weights=True)

    # Train the model
    model.fit(train_dataset_roberta, epochs=10, validation_data=test_dataset_roberta, callbacks=[early_stopping])

    # Evaluate the model
    y_true = test_data['class'].tolist()
    y_pred_logits = model.predict(test_dataset_roberta)["logits"]
    y_pred = tf.argmax(y_pred_logits, axis=1).numpy()

    # Calculate F1 score
    _, _, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted')
    
    return f1

study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=40)

print("Best hyperparameters: ", study.best_params)
print("Best F1-Score: ", study.best_value)

# Use the best hyperparameters to train the final model
best_gamma = study.best_params['gamma']
best_alpha = study.best_params['alpha']

# Define the Focal Loss with the best gamma and alpha
loss_fn = FocalLoss(gamma=best_gamma, alpha=best_alpha, class_weights=class_weights)

# Initialize the model with the best parameters
model = TFRobertaForSequenceClassification.from_pretrained('roberta-base', num_labels=2)

# Compile the model
optimizer = Adam(learning_rate=1e-5)
model.compile(optimizer=optimizer, loss=loss_fn, metrics=[tf.keras.metrics.SparseCategoricalAccuracy('accuracy')])

# Early stopping callback
early_stopping = EarlyStopping(monitor='val_loss', patience=2, restore_best_weights=True)

# Train the model
model.fit(train_dataset_roberta, epochs=10, validation_data=test_dataset_roberta, callbacks=[early_stopping])

# Save the best model
save_directory = 'C:/Personnel/EPFL/DeepLearning/project_hatspeech/HS_model'
model.save_pretrained(save_directory)
tokenizer_roberta.save_pretrained(save_directory)

# Load and print the best model
best_model = TFRobertaForSequenceClassification.from_pretrained(save_directory)
print(best_model.summary())

# Evaluate the model
y_true = test_data['class'].tolist()
y_pred_logits = best_model.predict(test_dataset_roberta)["logits"]
y_pred = tf.argmax(y_pred_logits, axis=1).numpy()

print("-------------- Model Classification Report --------------")
print(classification_report(y_true, y_pred))

# Calculate precision, recall, and F1-score for each class
precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average=None)
for i, class_name in enumerate(['Non-Hate Speech', 'Hate Speech']):
    print(f"Class: {class_name}")
    print(f"  Precision: {precision[i]:.4f}")
    print(f"  Recall: {recall[i]:.4f}")
    print(f"  F1-score: {f1[i]:.4f}")

# Calculate micro and macro F1-scores
micro_f1 = precision_recall_fscore_support(y_true, y_pred, average='micro')[2]
macro_f1 = precision_recall_fscore_support(y_true, y_pred, average='macro')[2]
weighted_f1 = precision_recall_fscore_support(y_true, y_pred, average='weighted')[2]

print(f"Micro F1-score: {micro_f1:.4f}")
print(f"Macro F1-score: {macro_f1:.4f}")
print(f"Weighted F1-score: {weighted_f1:.4f}")

# Plotting the Optuna optimization results
trial_numbers = [trial.number for trial in study.trials]
f1_scores = [trial.value for trial in study.trials]

plt.figure(figsize=(10, 6))
plt.plot(trial_numbers, f1_scores, marker='o')
plt.title('Optuna Hyperparameter Optimization Results')
plt.xlabel('Trial Number')
plt.ylabel('F1 Score')
plt.grid(True)
plt.show()

# Calculate and plot confusion matrix
conf_matrix = confusion_matrix(y_true, y_pred)
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', xticklabels=['Non-Hate Speech', 'Hate Speech'], yticklabels=['Non-Hate Speech', 'Hate Speech'])
plt.xlabel('Predicted Labels')
plt.ylabel('True Labels')
plt.title('Confusion Matrix')
plt.show()

# Identify misclassified labels
misclassified = {'True Label': [], 'Predicted Label': []}
for i in range(len(conf_matrix)):
    for j in range(len(conf_matrix)):
        if i != j:
            misclassified['True Label'].extend([i] * conf_matrix[i, j])
            misclassified['Predicted Label'].extend([j] * conf_matrix[i, j])

misclassified_df = pd.DataFrame(misclassified)
misclassified_df['True Label'] = misclassified_df['True Label'].map({0: 'Non-Hate Speech', 1: 'Hate Speech'})
misclassified_df['Predicted Label'] = misclassified_df['Predicted Label'].map({0: 'Non-Hate Speech', 1: 'Hate Speech'})

# Print misclassified labels
print(misclassified_df)