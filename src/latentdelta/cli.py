"""Small explicit CLI: preprocessing, two training stages, scoring, export."""
import argparse
from .config import load_config


def main():
    parser = argparse.ArgumentParser(prog='latentdelta')
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ['prepare', 'train-vae', 'train-response', 'run', 'evaluate', 'predict']:
        p = sub.add_parser(name)
        p.add_argument('--config', required=True)
        if name == 'evaluate':
            p.add_argument('--split', choices=['train', 'val', 'test'], default='val')
            p.add_argument('--output', required=True)
        if name == 'predict':
            p.add_argument('--query', required=True, help='Directory containing counts.npz and genes.txt')
            p.add_argument('--target', required=True)
            p.add_argument('--output', required=True)
    args = parser.parse_args()
    c = load_config(args.config)
    from .data import prepare
    from .training import train_vae, train_response
    from .inference import predict, evaluate
    if args.command in ['prepare', 'run']:
        prepare(c)
    if args.command in ['train-vae', 'run']:
        train_vae(c)
    if args.command in ['train-response', 'run']:
        train_response(c)
    if args.command == 'evaluate':
        evaluate(c, args.split, args.output)
    if args.command == 'predict':
        predict(c, args.query, args.target, args.output)


if __name__ == '__main__':
    main()
