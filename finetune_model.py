# finetune_model.py (Final Colab Version)

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

def finetune_gemma_model():
    # --- The ONLY line we are changing is the output_dir ---
    output_dir = "/content/drive/MyDrive/my-gemma-travel-model"

    model_name = "google/gemma-2-2b-it"
    print(f"Loading base model and tokenizer for '{model_name}' with QLoRA...")
    
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        attn_implementation='eager'
    )
    
    model = prepare_model_for_kbit_training(model)
    lora_config = LoraConfig(r=8, lora_alpha=32, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], lora_dropout=0.05, bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    dataset_path = "data/tourism_qa_train.jsonl"
    print(f"Loading and tokenizing dataset from '{dataset_path}'...")
    full_dataset = load_dataset('json', data_files=dataset_path, split='train')
    # Using all 1500 for the best quality model
    dataset = full_dataset.select(range(1500)) 

    def tokenize_function(examples):
        return tokenizer(examples['text'], truncation=True, padding='max_length', max_length=512)

    tokenized_dataset = dataset.map(tokenize_function, batched=True, remove_columns=full_dataset.column_names)
    
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=1,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        warmup_steps=10,
        logging_dir=f"{output_dir}/logs",
        logging_steps=10,
        save_strategy="epoch",
        report_to="none"
    )

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    trainer = Trainer(model=model, args=training_args, train_dataset=tokenized_dataset, data_collator=data_collator)

    print("Starting QLoRA fine-tuning...")
    trainer.train()
    print("Fine-tuning completed.")

    print(f"Saving the fine-tuned model to '{output_dir}'...")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    print("Gemma model saved successfully to Google Drive.")

if __name__ == "__main__":
    finetune_gemma_model()