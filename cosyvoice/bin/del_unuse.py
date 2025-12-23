import os
import argparse

import torch


def get_args():
    parser = argparse.ArgumentParser(description='Load a single model')
    parser.add_argument('--dst_model', required=True, help='destination model')
    parser.add_argument('--src_model', required=True, help='source model')

    args = parser.parse_args()
    print(args)
    return args


def main():
    args = get_args()
    print('Processing {}'.format(args.src_model))
    # Load a single model
    states = torch.load(args.src_model, map_location=torch.device('cpu'))
    # Remove unused keys
    if 'step' in states:
        del states['step']
    if 'epoch' in states:
        del states['epoch']

    print('Saving to {}'.format(args.dst_model))
    # Save the model
    torch.save(states, args.dst_model)


if __name__ == '__main__':
    main()