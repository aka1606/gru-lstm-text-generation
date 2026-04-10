import torch
import torch.nn as nn
from argparse import ArgumentParser
import os

# --- Configuration ---
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


class RNN(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, n_layers=1, dropout=0.5):
        super(RNN, self).__init__()
        self.hidden_size = hidden_size
        self.n_layers = n_layers
        self.encoder = nn.Embedding(input_size, hidden_size)
        self.gru = nn.GRU(hidden_size, hidden_size, n_layers, batch_first=True, dropout=dropout)
        self.decoder = nn.Linear(hidden_size, output_size)

    def forward(self, input_seq, hidden_state):
        embedding = self.encoder(input_seq)
        output, hidden_state = self.gru(embedding, hidden_state)
        output = output.contiguous().view(-1, self.hidden_size)
        output = self.decoder(output)
        return output, hidden_state

    def init_hidden(self, batch_size):
        return torch.zeros(self.n_layers, batch_size, self.hidden_size, device=device)

# --- Fonctions de conversion ---
def char_tensor(string_, char_to_idx):
    tensor = torch.zeros(len(string_)).long()
    for i, char in enumerate(string_):
        tensor[i] = char_to_idx.get(char, 0)
    return tensor

# --- Fonction de génération (MODIFIÉE) ---
def generate_text(model, start_text, char_to_idx, idx_to_char, length, temperature, is_torchscript=False):
    """Génère du texte à partir du modèle."""
    model.eval()
    generated_text = start_text
    
    # Initialisation du hidden state (différent selon le type de modèle)
    if is_torchscript:
        # Pour TorchScript, on crée manuellement le tenseur
        # On doit récupérer n_layers et hidden_size depuis le modèle
        # En TorchScript, ces infos sont dans les paramètres du GRU
        gru_state = list(model.parameters())[2]  # Le 3ème paramètre est le weight du GRU
        n_layers = gru_state.shape[0] // gru_state.shape[1]
        hidden_size = gru_state.shape[1]
        hidden = torch.zeros(n_layers, 1, hidden_size, device=device)
    else:
        # Pour un modèle standard, on utilise la méthode
        hidden = model.init_hidden(1)

    if start_text:
        prime_input = char_tensor(start_text, char_to_idx).unsqueeze(0).to(device)
        for p in range(len(start_text) - 1):
            _, hidden = model(prime_input[:, p].view(1, 1), hidden)
        last_char = start_text[-1]
    else:
        last_char = '\n'

    input_tensor = char_tensor(last_char, char_to_idx).unsqueeze(0).to(device)

    for _ in range(length):
        output, hidden = model(input_tensor, hidden)
        if temperature <= 0:
            top_i = torch.argmax(output.data.view(-1))
        else:
            output_dist = output.data.view(-1).div(temperature).exp()
            top_i = torch.multinomial(output_dist, 1)[0]
        predicted_char = idx_to_char[top_i.item()]
        generated_text += predicted_char
        input_tensor = char_tensor(predicted_char, char_to_idx).unsqueeze(0).to(device)

    return generated_text

# --- Script Principal (MODIFIÉ) ---
def main():
    parser = ArgumentParser(description="Génération de texte avec un modèle RNN entraîné.")
    parser.add_argument('--model', type=str, required=True, help="Chemin vers le modèle .pt")
    parser.add_argument('--hidden_size', type=int, default=256, help="Taille de la couche cachée du modèle.")
    parser.add_argument('--num_layers', type=int, default=3, help="Nombre de couches du modèle.")
    parser.add_argument('--length', type=int, default=400, help="Nombre de caractères à générer.")
    parser.add_argument('--temperature', type=float, default=0.8, help="Contrôle le hasard de la génération.")
    parser.add_argument('--interactive', action='store_true', help="Lancer en mode interactif.")
    args = parser.parse_args()

    # --- Chargement du vocabulaire ---
    try:
        with open("data/processed/vocab.txt", 'r', encoding='utf-8') as f:
            all_characters = f.read()
        if '\n' not in all_characters: all_characters += '\n'
        n_characters = len(all_characters)
        char_to_idx = {ch: i for i, ch in enumerate(all_characters)}
        idx_to_char = {i: ch for i, ch in enumerate(all_characters)}
    except FileNotFoundError:
        print("❌ ERREUR: 'data/processed/vocab.txt' introuvable.")
        return

    # --- Chargement du modèle ---
    is_torchscript = False
    try:
        if args.model.endswith('_traced.pt'):
            # Chargement TorchScript
            model = torch.jit.load(args.model, map_location=device)
            is_torchscript = True
            print(f"✅ Modèle TorchScript chargé (optimisé)")
        else:
            # Chargement standard
            model = RNN(n_characters, args.hidden_size, n_characters, args.num_layers).to(device)
            model.load_state_dict(torch.load(args.model, map_location=device))
            print(f"✅ Modèle standard chargé: {args.num_layers} couches, hidden_size={args.hidden_size}")
        
        model.eval()
    except Exception as e:
        print(f"❌ ERREUR lors du chargement du modèle: {e}")
        return

    # --- Logique de mode ---
    if args.interactive:
        print("--- Mode Interactif ---")
        print("Entrez le début d'une phrase (ou 'exit' pour quitter).")
        while True:
            start_text = input(">> ")
            if start_text.lower() in ['exit', 'quit']:
                break
            if not start_text:
                continue
            
            print("\n--- Génération ---")
            generated = generate_text(model, start_text, char_to_idx, idx_to_char, 
                                      args.length, args.temperature, is_torchscript)
            print(generated)
            print("\n" + "="*80)
    else:
        print("--- Mode Non-Interactif ---")
        print("Utilisez --interactive pour un prompt.")
        start_text = "To be or not to be"
        print(f"Génération à partir du texte par défaut: '{start_text}'")
        generated = generate_text(model, start_text, char_to_idx, idx_to_char, 
                                  args.length, args.temperature, is_torchscript)
        print(generated)

if __name__ == '__main__':
    main()