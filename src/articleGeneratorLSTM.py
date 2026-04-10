import torch
import torch.nn as nn
import random
import time
import math
import os
import numpy as np
from argparse import ArgumentParser

# --- GPU ou APPLE silicon ---
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f" Using device: {device.type.upper()}")

# --- Chargement Vocabulaire ---
try:
    with open("data/processed/vocab.txt", 'r', encoding='utf-8') as f:
        all_characters = f.read()
    if '\n' not in all_characters:
        all_characters += '\n'
    n_characters = len(all_characters)
    char_to_idx = {ch: i for i, ch in enumerate(all_characters)}
    print(f" Vocabulaire chargé: {n_characters} caractères.")
except FileNotFoundError:
    print(" ERREUR: 'data/processed/vocab.txt' introuvable.")
    exit()

# --- Modèle  LSTM ---  
class RNN(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, n_layers=1, dropout=0.5):
        super(RNN, self).__init__()
        self.hidden_size = hidden_size
        self.n_layers = n_layers

# transforme le caractere en un vecteur de taille 256 
        self.encoder = nn.Embedding(input_size, hidden_size)
       
        real_dropout = dropout if n_layers > 1 else 0

        self.lstm = nn.LSTM(
            hidden_size, hidden_size,
            n_layers,
            batch_first=True,
            dropout=real_dropout
        )
            #sortie de hidden size et fanction d'activation pour voir probabilité des caractères
        self.decoder = nn.Linear(hidden_size, output_size)

    def forward(self, input_seq, hidden_state):
        #  Désactiver automatiquement le dropout en inference
        if not self.training:
            self.lstm.dropout = 0

        embedding = self.encoder(input_seq)
        output, hidden_state = self.lstm(embedding, hidden_state)
        output = output.contiguous().view(-1, self.hidden_size)
        output = self.decoder(output)
        return output, hidden_state

    def init_hidden(self, batch_size):
        h = torch.zeros(self.n_layers, batch_size, self.hidden_size, device=device)
        c = torch.zeros(self.n_layers, batch_size, self.hidden_size, device=device)
        return (h, c)


# --- Fonctions de données ---
def char_tensor(string_):
    tensor = torch.zeros(len(string_)).long()
    for i, char in enumerate(string_):
        tensor[i] = char_to_idx.get(char, 0)
    return tensor

def get_random_batch(file_content, file_len, batch_size, chunk_len):
    inputs = torch.zeros(batch_size, chunk_len).long()
    targets = torch.zeros(batch_size, chunk_len).long()

    for i in range(batch_size):
        start_index = random.randint(0, file_len - chunk_len - 1)
        end_index = start_index + chunk_len + 1
        chunk = file_content[start_index:end_index]
        inputs[i] = char_tensor(chunk[:-1])
        targets[i] = char_tensor(chunk[1:])

    return inputs.to(device), targets.to(device)


# --- Entraînement ---
def train(model, optimizer, criterion, file_content, file_len, batch_size, chunk_len):
    model.train()
    
    hidden = model.init_hidden(batch_size)
    hidden = (hidden[0].detach(), hidden[1].detach())
    
    model.zero_grad()

    inp, target = get_random_batch(file_content, file_len, batch_size, chunk_len)
    output, hidden = model(inp, hidden)

    loss = criterion(output, target.view(-1))
    loss.backward()
    optimizer.step()

    return loss.item()

# --- Validation ---
def evaluate(model, criterion, val_content, batch_size, chunk_len):
    model.eval()
    with torch.inference_mode():

        hidden = model.init_hidden(batch_size)
        hidden = (hidden[0].detach(), hidden[1].detach())
        
        inp, target = get_random_batch(val_content, len(val_content), batch_size, chunk_len)
        output, _ = model(inp, hidden)
        loss = criterion(output, target.view(-1))
    return loss.item()


# --- Script Principal ---
if __name__ == '__main__':
    parser = ArgumentParser(description="Entraînement RNN GRU optimisé.")
    parser.add_argument("--training_data", default="data/processed/train.txt")
    parser.add_argument("--validation_data", default="data/processed/val.txt")
    parser.add_argument("--run_name", default="lstm_512_model")
    parser.add_argument("--models_dir", default='models')
    parser.add_argument('--num_layers', default=3, type=int)
    parser.add_argument('--hidden_size', default=512, type=int)
    parser.add_argument('--max_epochs', default=20000, type=int)
    parser.add_argument('--batch_size', default=128, type=int)
    parser.add_argument('--chunk_len', default=150, type=int)
    parser.add_argument('--learning_rate', default=0.002, type=float)
    parser.add_argument('--dropout', default=0.5, type=float)
    parser.add_argument('--model', default='', type=str, help="Chemin du modèle à charger (optionnel)")
    args = parser.parse_args()

    # --- Chargement données ---
    train_file = open(args.training_data, encoding='utf-8').read()
    val_file = open(args.validation_data, encoding='utf-8').read()

    # --- Modèle ---
    model = RNN(n_characters, args.hidden_size, n_characters,
                args.num_layers, args.dropout).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    criterion = nn.CrossEntropyLoss()

    print("\n--- Configuration ---")
    print(f"Modèle: {args.num_layers} couches, {args.hidden_size} hidden, {args.dropout} dropout")
    print(f"Données: {args.max_epochs} epochs, {args.batch_size} batch, {args.chunk_len} seq len")
    print("---------------------\n")

    # --- Chargement optionnel du modèle (pour reprendre l'entraînement) ---
    if args.model:
        try:
            if args.model.endswith('_traced.pt'):
                print("  Impossible de reprendre depuis TorchScript")
                print("   Utilisez un modèle .pt standard")
                exit()
            else:
                checkpoint = torch.load(args.model, map_location=device)
                model.load_state_dict(checkpoint)
                print(f" Modèle chargé depuis {args.model} (reprise entraînement)")
        except Exception as e:
            print(f"  Erreur: {e}")
            print("   Démarrage d'un nouvel entraînement")
    else:
        print(" Nouvel entraînement")

    # --- Early Stopping ---
    best_val_loss = float('inf')
    patience = 5
    patience_counter = 0
    eval_every = 200

    start = time.time()

    for epoch in range(1, args.max_epochs + 1):
        train_loss = train(model, optimizer, criterion,
                           train_file, len(train_file),
                           args.batch_size, args.chunk_len)

        if epoch % eval_every == 0:
            val_loss = evaluate(model, criterion, val_file,
                                args.batch_size, args.chunk_len)

            print(f'[{time.time()-start:.0f}s ({epoch} {epoch/args.max_epochs*100:.0f}%)] '
                  f'Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}')

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0

                os.makedirs(args.models_dir, exist_ok=True)
                save_path = os.path.join(args.models_dir, f"{args.run_name}.pt")
                torch.save(model.state_dict(), save_path)

                print(f'   ->  Nouveau meilleur modèle sauvegardé: {save_path}')
            else:
                patience_counter += 1

            if patience_counter >= patience:
                print("\n--- Arrêt précoce ---")
                break

    print("\n Entraînement terminé.")

   
    print("\nConversion TorchScript...")

    example_input = torch.randint(0, n_characters, (1, args.chunk_len)).to(device)
    example_hidden = model.init_hidden(1)

    traced = torch.jit.trace(model, (example_input, example_hidden))
    ts_path = os.path.join(args.models_dir, f"{args.run_name}_traced.pt")
    torch.jit.save(traced, ts_path)

    print(f"  Modèle TorchScript sauvegardé: {ts_path}")
