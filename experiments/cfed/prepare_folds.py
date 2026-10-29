"""Build the two lesion-level development partitions in section 6.3."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedGroupKFold

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('manifest', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    data = pd.read_csv(args.manifest, usecols=['image_id','lesion_id','dx'])
    assert len(data) == data.image_id.nunique() == 10015
    assert not data.isna().any().any()
    assert data.groupby('lesion_id').dx.nunique().eq(1).all()
    lesions = data[['lesion_id','dx']].drop_duplicates().sort_values('lesion_id').reset_index(drop=True)
    assert len(lesions) == 7470
    data = data[['image_id','lesion_id','dx']].sort_values('image_id')
    seeds = []
    for repeat in range(2):
        seed = repeat
        while True:
            splitter = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
            folds = pd.Series(-1,index=lesions.index)
            for fold, (_, held_out) in enumerate(splitter.split(lesions, lesions.dx, lesions.lesion_id)):
                folds.iloc[held_out] = fold
            counts = pd.crosstab(folds, lesions.dx)
            if seed not in seeds and counts.df.min() >= 12 and counts.vasc.min() >= 15:
                break
            seed += 1
        seeds.append(seed)
        data[f'fold_r{repeat}'] = data.lesion_id.map(dict(zip(lesions.lesion_id,folds)))
        print(f'Repeat {repeat}, seed {seed}\n{counts}')
    args.output.mkdir(parents=True,exist_ok=True)
    path = args.output/'folds.csv'
    data.to_csv(path,index=False)
    hold = data[data.fold_r0 == 4]
    record = dict(partition_seeds=seeds,sklearn=sklearn.__version__,input_sha256=digest(args.manifest),
                  folds_sha256=digest(path),pilot_images=len(hold),pilot_lesions=hold.lesion_id.nunique())
    (args.output/'folds_audit.json').write_text(json.dumps(record,indent=2)+'\n')
    print(record)
if __name__ == '__main__':
    main()
