# preprocess.py
import re, random, argparse, os
from unidecode import unidecode
random.seed(42)

def tokenize_to_words(text):
    # Inclut la ponctuation importante pour Shakespeare
    tokens = re.findall(r"[A-Za-z0-9@#\$%&\*\+\-_=~']+|[.,!?;:]", text)
    return tokens

def tokenize_to_sentences(text):
    """Découpe le texte en phrases (séparées par ., !, ?)"""
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 10]
    return sentences

def main(args):
    if not os.path.exists(args.input):
        raise FileNotFoundError(f"Fichier {args.input} introuvable.")
    
    raw = open(args.input, 'r', encoding='utf-8').read()
    raw = unidecode(raw)
    
    if args.mode == 'words':
        items = tokenize_to_words(raw)
    elif args.mode == 'sentences':
        items = tokenize_to_sentences(raw)
    else:
        items = [line.strip() for line in raw.splitlines() if line.strip()]
    
    # Filtrer par longueur
    items = [it for it in items if args.min_len <= len(it) <= args.max_len]
    print(f"Total items après filtrage: {len(items)}")
    
    # Statistiques
    lengths = [len(it) for it in items]
    print(f"Longueur moyenne: {sum(lengths)/len(lengths):.2f}")
    print(f"Longueur min/max: {min(lengths)}/{max(lengths)}")
    
    # Mélanger et diviser
    random.shuffle(items)
    n = len(items)
    n_train = int(n * args.train_frac)
    n_val = int(n * args.val_frac)
    train = items[:n_train]
    val = items[n_train:n_train + n_val]
    test = items[n_train + n_val:]

    # Vocabulaire depuis TOUTES les données (pas seulement train)
    chars = sorted(list(set(''.join(items))))
    with open(os.path.join(args.out_dir, 'vocab.txt'), 'w', encoding='utf-8') as f:
        f.write(''.join(chars))
    print(f"Vocabulaire créé: {len(chars)} caractères uniques")

    # Sauvegarder
    for name, part in [('train', train), ('val', val), ('test', test)]:
        path = os.path.join(args.out_dir, f"{name}.txt")
        with open(path, 'w', encoding='utf-8') as f:
            f.write("\n".join(part))
        print(f"Sauvegardé {name}: {len(part)} items → {path}")

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Prétraitement de texte pour génération")
    p.add_argument('--input', default='shakespeare.txt', help="Fichier texte source")
    p.add_argument('--out_dir', default='data/processed', help="Dossier de sortie")
    p.add_argument('--mode', choices=['words','lines','sentences'], default='sentences',
                   help='words: tokenise en mots | lines: garde les lignes entières | sentences: découpe en phrases')
    p.add_argument('--train_frac', type=float, default=0.8, help="Fraction train (0-1)")
    p.add_argument('--val_frac', type=float, default=0.1, help="Fraction validation")
    p.add_argument('--min_len', type=int, default=20, help="Longueur minimale en caractères")
    p.add_argument('--max_len', type=int, default=150, help="Longueur maximale")
    args = p.parse_args()
    
    os.makedirs(args.out_dir, exist_ok=True)
    main(args)