"""
Benchmark : GRU 512 vs LSTM 512
================================
Compare les performances et sauvegarde le rapport.
"""

import torch
import torch.nn as nn
from pathlib import Path
from datetime import datetime

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

class GRU_Model(nn.Module):
    def __init__(self, vocab_size, hidden_size=512, n_layers=3, dropout=0.5):
        super(GRU_Model, self).__init__()
        self.hidden_size = hidden_size
        self.n_layers = n_layers
        self.encoder = nn.Embedding(vocab_size, hidden_size)
        real_dropout = dropout if n_layers > 1 else 0
        self.gru = nn.GRU(hidden_size, hidden_size, n_layers, dropout=real_dropout, batch_first=True)
        self.decoder = nn.Linear(hidden_size, vocab_size)
        
    def forward(self, x, hidden):
        x = self.encoder(x)
        output, hidden = self.gru(x, hidden)
        output = output.contiguous().view(-1, self.hidden_size)
        output = self.decoder(output)
        return output, hidden
    
    def init_hidden(self, batch_size):
        return torch.zeros(self.n_layers, batch_size, self.hidden_size, device=device)


class LSTM_Model(nn.Module):
    def __init__(self, vocab_size, hidden_size=512, n_layers=3, dropout=0.5):
        super(LSTM_Model, self).__init__()
        self.hidden_size = hidden_size
        self.n_layers = n_layers
        self.encoder = nn.Embedding(vocab_size, hidden_size)
        real_dropout = dropout if n_layers > 1 else 0
        self.lstm = nn.LSTM(hidden_size, hidden_size, n_layers, dropout=real_dropout, batch_first=True)
        self.decoder = nn.Linear(hidden_size, vocab_size)
        
    def forward(self, x, hidden):
        x = self.encoder(x)
        output, hidden = self.lstm(x, hidden)
        output = output.contiguous().view(-1, self.hidden_size)
        output = self.decoder(output)
        return output, hidden
    
    def init_hidden(self, batch_size):
        h = torch.zeros(self.n_layers, batch_size, self.hidden_size, device=device)
        c = torch.zeros(self.n_layers, batch_size, self.hidden_size, device=device)
        return (h, c)


def load_vocab(vocab_path):
    with open(vocab_path, 'r', encoding='utf-8') as f:
        chars = f.read()
    if '\n' not in chars:
        chars += '\n'
    char_to_idx = {ch: i for i, ch in enumerate(chars)}
    idx_to_char = {i: ch for i, ch in enumerate(chars)}
    return chars, char_to_idx, idx_to_char


def load_data(data_path, char_to_idx):
    with open(data_path, 'r', encoding='utf-8') as f:
        text = f.read()
    return torch.tensor([char_to_idx.get(c, 0) for c in text], dtype=torch.long)


def evaluate_model(model, data, vocab_size, chunk_len=150):
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss, total_correct, total_chars, num_chunks = 0, 0, 0, 0
    
    with torch.no_grad():
        for i in range(0, len(data) - chunk_len - 1, chunk_len):
            inputs = data[i:i+chunk_len].unsqueeze(0).to(device)
            targets = data[i+1:i+chunk_len+1].unsqueeze(0).to(device)
            hidden = model.init_hidden(1)
            output, _ = model(inputs, hidden)
            loss = criterion(output.view(-1, vocab_size), targets.view(-1))
            total_loss += loss.item()
            predictions = output.argmax(dim=-1)
            total_correct += (predictions == targets).sum().item()
            total_chars += targets.numel()
            num_chunks += 1
    
    avg_loss = total_loss / num_chunks
    perplexity = torch.exp(torch.tensor(avg_loss)).item()
    accuracy = total_correct / total_chars * 100
    return avg_loss, perplexity, accuracy


def generate_text(model, start_text, char_to_idx, idx_to_char, length=200, temperature=0.8):
    model.eval()
    hidden = model.init_hidden(1)
    for char in start_text[:-1]:
        input_tensor = torch.tensor([[char_to_idx.get(char, 0)]], device=device)
        _, hidden = model(input_tensor, hidden)
    
    current_char = start_text[-1]
    generated = start_text
    
    with torch.no_grad():
        for _ in range(length):
            input_tensor = torch.tensor([[char_to_idx.get(current_char, 0)]], device=device)
            output, hidden = model(input_tensor, hidden)
            output = output.squeeze() / temperature
            probs = torch.softmax(output, dim=-1)
            next_idx = torch.multinomial(probs, 1).item()
            current_char = idx_to_char[next_idx]
            generated += current_char
    return generated


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def main():
    lines = []
    
    def log(text=""):
        print(text)
        lines.append(text)
    
    log("=" * 70)
    log("BENCHMARK : GRU 512 vs LSTM 512")
    log("=" * 70)
    log(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    log(f"Device: {device}")
    
    chars, char_to_idx, idx_to_char = load_vocab("data/processed/vocab.txt")
    vocab_size = len(chars)
    log(f"Vocabulaire: {vocab_size} caracteres")
    
    val_data = load_data("data/processed/val.txt", char_to_idx)
    test_data = load_data("data/processed/test.txt", char_to_idx)
    log(f"Validation: {len(val_data):,} chars | Test: {len(test_data):,} chars")
    log()
    
    # Charger modeles
    log("-" * 70)
    log("MODELES")
    log("-" * 70)
    
    gru = GRU_Model(vocab_size, hidden_size=512, n_layers=3)
    gru.load_state_dict(torch.load("models/gru_512_model.pt", map_location=device, weights_only=True))
    gru.to(device)
    gru_params = count_parameters(gru)
    log(f"GRU 512:  {gru_params:,} parametres")
    
    lstm = LSTM_Model(vocab_size, hidden_size=512, n_layers=3)
    lstm.load_state_dict(torch.load("models/lstm_512_model.pt", map_location=device, weights_only=True))
    lstm.to(device)
    lstm_params = count_parameters(lstm)
    log(f"LSTM 512: {lstm_params:,} parametres")
    log()
    
    # Evaluation
    log("-" * 70)
    log("EVALUATION")
    log("-" * 70)
    
    gru_val = evaluate_model(gru, val_data, vocab_size)
    log(f"GRU 512  -> Val Loss: {gru_val[0]:.4f} | Perplexite: {gru_val[1]:.2f} | Accuracy: {gru_val[2]:.2f}%")
    
    lstm_val = evaluate_model(lstm, val_data, vocab_size)
    log(f"LSTM 512 -> Val Loss: {lstm_val[0]:.4f} | Perplexite: {lstm_val[1]:.2f} | Accuracy: {lstm_val[2]:.2f}%")
    
    gru_test = evaluate_model(gru, test_data, vocab_size)
    log(f"GRU 512  -> Test Loss: {gru_test[0]:.4f} | Perplexite: {gru_test[1]:.2f} | Accuracy: {gru_test[2]:.2f}%")
    
    lstm_test = evaluate_model(lstm, test_data, vocab_size)
    log(f"LSTM 512 -> Test Loss: {lstm_test[0]:.4f} | Perplexite: {lstm_test[1]:.2f} | Accuracy: {lstm_test[2]:.2f}%")
    log()
    
    # Tableau recapitulatif
    log("-" * 70)
    log("TABLEAU RECAPITULATIF")
    log("-" * 70)
    log(f"{'Metrique':<20} {'GRU 512':>15} {'LSTM 512':>15} {'Gagnant':>12}")
    log("-" * 70)
    
    log(f"{'Parametres':<20} {gru_params:>15,} {lstm_params:>15,} {'GRU':>12}")
    
    winner = "GRU" if gru_val[0] < lstm_val[0] else "LSTM"
    log(f"{'Val Loss':<20} {gru_val[0]:>15.4f} {lstm_val[0]:>15.4f} {winner:>12}")
    
    winner = "GRU" if gru_val[1] < lstm_val[1] else "LSTM"
    log(f"{'Val Perplexite':<20} {gru_val[1]:>15.2f} {lstm_val[1]:>15.2f} {winner:>12}")
    
    winner = "GRU" if gru_val[2] > lstm_val[2] else "LSTM"
    log(f"{'Val Accuracy (%)':<20} {gru_val[2]:>15.2f} {lstm_val[2]:>15.2f} {winner:>12}")
    
    winner = "GRU" if gru_test[0] < lstm_test[0] else "LSTM"
    log(f"{'Test Loss':<20} {gru_test[0]:>15.4f} {lstm_test[0]:>15.4f} {winner:>12}")
    log()
    
    # Generation
    log("-" * 70)
    log("GENERATION DE TEXTE (prompt: 'The king')")
    log("-" * 70)
    
    log("\nGRU 512:")
    log("-" * 40)
    gru_text = generate_text(gru, "The king", char_to_idx, idx_to_char, length=300)
    log(gru_text)
    
    log("\nLSTM 512:")
    log("-" * 40)
    lstm_text = generate_text(lstm, "The king", char_to_idx, idx_to_char, length=300)
    log(lstm_text)
    log()
    
    # Conclusion
    log("=" * 70)
    log("CONCLUSION")
    log("=" * 70)
    
    gru_wins = sum([
        gru_val[0] < lstm_val[0],
        gru_val[2] > lstm_val[2],
        gru_test[0] < lstm_test[0]
    ])
    
    if gru_wins >= 2:
        improvement = (lstm_val[0] - gru_val[0]) / lstm_val[0] * 100
        log(f"Le GRU 512 est MEILLEUR ({gru_wins}/3 victoires)")
        log(f"Amelioration de {improvement:.1f}% sur le Val Loss")
        log(f"Avantage: {lstm_params - gru_params:,} parametres en moins")
    else:
        improvement = (gru_val[0] - lstm_val[0]) / gru_val[0] * 100
        log(f"Le LSTM 512 est MEILLEUR ({3-gru_wins}/3 victoires)")
        log(f"Amelioration de {improvement:.1f}% sur le Val Loss")
    
    log()
    log("Explication:")
    log("- Le GRU a 2 portes (reset, update) vs 3 pour LSTM (forget, input, output)")
    log("- Le GRU est plus simple donc generalise mieux sur petit dataset")
    log("- LSTM serait meilleur avec plus de donnees ou sequences plus longues")
    log("=" * 70)
    
    # Sauvegarder le rapport
    report_path = "benchmark_results.txt"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    
    log(f"\nRapport sauvegarde dans: {report_path}")


if __name__ == "__main__":
    main()
