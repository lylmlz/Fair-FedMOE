# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Partly revised by YZ @UCL&Moorfields
# --------------------------------------------------------

import os
from PIL import Image
import numpy as np
import pandas as pd
import joblib
import torch
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split
from sklearn.utils import resample
from timm.data import create_transform
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from torch.utils.data import Dataset
from typing import Optional, Callable, Tuple, List, Union, Dict


def find_all_files(directory, suffix='jpg'):
    files = []
    for file in os.listdir(directory):
        if file.endswith(suffix):
            files.append(file)
    return sorted(files)


class privateDataset(Dataset):
    def __init__(
            self,
            dataset_dir: str = '',
            img_path_column: str = '',
            subset: Optional[pd.DataFrame] = None,
            preprocess: Optional[Callable] = None,
            task_column: str = '',
            fairness: bool = False,
            fairness_columns: Optional[Dict[str, str]] = None,
            absolute_path: bool = False,
            split_columns: str = 'split'
    ):
        self.preprocess = preprocess
        self.dataset_dir = dataset_dir
        self.img_path_column = img_path_column
        self.task_column = task_column
        self.fairness = fairness
        self.absolute_path = absolute_path
        self.split_columns = split_columns

        # Handle fairness configuration
        if fairness and fairness_columns is not None:
            # Verify supported attribute types
            valid_attributes = {'age', 'gender', 'race', 'ethnicity', 'language'}
            for attr in fairness_columns.keys():
                if attr not in valid_attributes:
                    raise ValueError(f"Unsupported fairness attribute: {attr}. Supported: {valid_attributes}")

            self.fairness_attributes = list(fairness_columns.keys())
            self.fairness_columns = fairness_columns

            # Determine the evaluation mode based on the number of attributes
            self.is_single_attribute = len(self.fairness_attributes) == 1
        else:
            self.fairness_attributes = []
            self.fairness_columns = {}
            self.is_single_attribute = True

        if not os.path.exists(self.dataset_dir):
            raise RuntimeError(f"The data directory does not exist: {self.dataset_dir}")

        self.files = subset
        if self.files is None or len(self.files) == 0:
            raise RuntimeError(f"No data provided")

        # Reset index to ensure continuity
        self.files = self.files.reset_index(drop=True)

    def _process_age(self, age_value) -> int:
        """Processing age attributes: 0-young (<35), 1-middle-aged (35-65), 2-elderly (>=65), -1- missing value"""
        if pd.isna(age_value) or age_value == "NA":
            return -1
        try:
            return int(float(age_value))
        except (ValueError, TypeError):
            return -1

    def _process_gender(self, gender_value) -> int:
        """Processing gender attributes: 0-male, 1-female, -1- missing value"""
        if pd.isna(gender_value) or gender_value == "NA":
            return -1
        try:
            return int(gender_value)
        except (ValueError, TypeError):
            # If it is a string, map it
            gender_str = str(gender_value).lower().strip()
            gender_mapping = {
                'male': 1, 'm': 1, '男': 1, 'Male': 1,
                'female': 0, 'f': 0, '女': 0, 'Female': 0
            }
            return gender_mapping.get(gender_str, -1)

    def _process_race(self, race_value) -> int:
        """Handling racial attributes: directly return integer values, -1- missing values"""
        if pd.isna(race_value) or race_value == "NA":
            return -1
        try:
            return int(race_value)
        except (ValueError, TypeError):
            if race_value == "Chinese":
                return 0
            elif race_value == "Indian":
                return 1
            elif race_value == "Malay":
                return 2
            elif race_value == "Others":
                return 3
            elif race_value == "black":
                return 0
            elif race_value == "white":
                return 1
            elif race_value == "asian":
                 return 2
            return -1

    def _process_ethnicity(self, eth_value) -> int:
        """Processing ethnicity attributes: 0-hispanic, 1-non-hispanic, -1- missing value or unknown"""
        if pd.isna(eth_value) or eth_value == "NA":
            return -1
        try:
            return int(float(eth_value))
        except (ValueError, TypeError):
            if eth_value == "hispanic":
                return 0
            elif eth_value == "non-hispanic":
                return 1
            return -1

    def _process_language(self, lan_value) -> int:
        """Processing language attributes: 0-english, 1-other, 2-spanish, -1- missing value or unknown"""
        if pd.isna(lan_value) or lan_value == "NA":
            return -1
        try:
            return int(float(lan_value))
        except (ValueError, TypeError):
            if lan_value == "english":
                return 0
            elif lan_value == "spanish":
                return 1
            elif lan_value == "other" or lan_value == "other languages":
                return 2
            return -1

    def _get_attribute_value(self, attribute_type: str, idx: int) -> int:
        """Obtain the corresponding attribute value based on the attribute type"""
        column_name = self.fairness_columns[attribute_type]

        if attribute_type == "age":
            return self._process_age(self.files.iloc[idx][column_name])
        elif attribute_type == "gender":
            return self._process_gender(self.files.iloc[idx][column_name])
        elif attribute_type == "race":
            return self._process_race(self.files.iloc[idx][column_name])
        elif attribute_type == "ethnicity":
            return self._process_ethnicity(self.files.iloc[idx][column_name])
        elif attribute_type == "language":
            return self._process_language(self.files.iloc[idx][column_name])
        else:
            raise ValueError(f"Unsupported attribute type: {attribute_type}")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> Union[
        Tuple[torch.Tensor, int], Tuple[torch.Tensor, int, int], Tuple[torch.Tensor, int, List[int]]]:
        if idx >= len(self.files):
            raise IndexError(f"Index {idx} out of range for dataset with {len(self.files)} samples")
        img_path, img_data = None, None
        idx = int(idx)
        row = self.files.iloc[idx]

        if '.npz' in row[self.img_path_column] and ('HavardFairness' in self.dataset_dir or 'FairFedMed' in self.dataset_dir):
            if 'HavardFairness' in self.dataset_dir:
                if row[self.split_columns] == 'training':
                    img_path = os.path.join(self.dataset_dir, 'Training', row[self.img_path_column])
                elif row[self.split_columns] == 'validation':
                    img_path = os.path.join(self.dataset_dir, 'Validation', row[self.img_path_column])
                elif row[self.split_columns] == 'test':
                    img_path = os.path.join(self.dataset_dir, 'Test', row[self.img_path_column])
                img_data = Image.fromarray(np.load(img_path)['slo_fundus'], mode='L').convert('RGB')
            else:
                if row[self.split_columns] == 'train':
                    img_path = os.path.join(self.dataset_dir, row[self.img_path_column])
                elif row[self.split_columns] == 'val':
                    img_path = os.path.join(self.dataset_dir, row[self.img_path_column])
                elif row[self.split_columns] == 'test':
                    img_path = os.path.join(self.dataset_dir, row[self.img_path_column])
                img_data = Image.fromarray(np.load(img_path)['slo_fundus'], mode='L').convert('RGB')
        else:
            if self.absolute_path:
                img_path = row[self.img_path_column]
            else:
                if 'Havard-GF' in self.dataset_dir:
                    if row[self.split_columns] == 'training':
                        img_path = os.path.join(self.dataset_dir, 'Training', row[self.img_path_column])
                    elif row[self.split_columns] == 'validation':
                        img_path = os.path.join(self.dataset_dir, 'Validation', row[self.img_path_column])
                    elif row[self.split_columns] == 'test':
                        img_path = os.path.join(self.dataset_dir, 'Test', row[self.img_path_column])
                else:

                    img_path = os.path.join(self.dataset_dir, row[self.img_path_column].replace('./', ''))
            img_data = Image.open(img_path).convert('RGB')

        if self.preprocess is not None:
            img_data = self.preprocess(img_data)

        try:
            label = int(row[self.task_column])
        except (ValueError, TypeError):
            if row[self.task_column] == 'no':
                label = 0
            elif row[self.task_column] == 'yes':
                label = 1
            else:
                raise 'Currently, the label column only supports numeric values or yes/no'

        if self.fairness and self.fairness_attributes:
            if self.is_single_attribute:
                # Single dimensional mode: returns a single attribute value
                attr_type = self.fairness_attributes[0]
                attr_value = self._get_attribute_value(attr_type, idx)
                return img_data, label, attr_value
            else:
                # Multi dimensional mode: Return attribute list
                attributes = []
                for attr_type in self.fairness_attributes:
                    attr_value = self._get_attribute_value(attr_type, idx)
                    attributes.append(attr_value)
                return img_data, label, torch.tensor(attributes, dtype=torch.long)

        return img_data, label


def caculate_sample_cls(df, task_column):
    count_result = df[task_column].value_counts()
    if set(df[task_column].dropna().unique()) == {'yes', 'no'}:
        count_result = count_result.reindex(['no', 'yes']).values
    else:
        count_result = count_result.sort_index().values
    return count_result


def private_Split_Data(data_path, label_path, transform_train, transform_val, out_eval=False, fairness=False, img_path_column='image_id', task_column="DR_ICDR", attribute_columns={'gender':'patient_sex', 'age': 'patient_age'}, split_columns="use", absolute_path=False):
    df = pd.read_csv(label_path)
    df = df.dropna(subset=[task_column])
    train_data, val_data, test_data = None, None, None
    if out_eval:
        print(f"Test data shape: {df.shape}")
        samples_per_cls = caculate_sample_cls(df, task_column)
        test_data = privateDataset(data_path, img_path_column, df, transform_val, task_column, fairness, attribute_columns, absolute_path)
    else:
        data_split_value = df[split_columns].str.lower().unique()
        if 'train' in data_split_value:
            train_data_index = df.loc[df[split_columns].str.lower() == 'train']
        elif 'training' in data_split_value:
            train_data_index = df.loc[df[split_columns].str.lower() == 'training']
        else:
            raise "Please use train or Training to represent the train dataset in the data partition column"

        if 'val' in data_split_value:
            val_data_index = df.loc[df[split_columns].str.lower() == 'val']
        elif 'validation' in data_split_value:
            val_data_index = df.loc[df[split_columns].str.lower() == 'validation']
        else:
            raise "Please use val or Validation to represent the validation dataset in the data partition column"

        if 'test' in data_split_value:
            test_data_index = df.loc[df[split_columns].str.lower() == 'test']
        elif 'testing' in data_split_value:
            test_data_index = df.loc[df[split_columns].str.lower() == 'testing']
        else:
            raise "Please use test or Test to represent the test dataset in the data partition column"

        # print(f"Train data shape: {train_data_index.shape}")
        # print(f"Validation data shape: {val_data_index.shape}")
        # print(f"Test data shape: {test_data_index.shape}")

        samples_per_cls = caculate_sample_cls(train_data_index, task_column)

        train_data = privateDataset(data_path, img_path_column, train_data_index, transform_train, task_column,
                                    fairness, attribute_columns, absolute_path, split_columns)
        val_data = privateDataset(data_path, img_path_column, val_data_index, transform_val, task_column,
                                  fairness, attribute_columns, absolute_path, split_columns)
        test_data = privateDataset(data_path, img_path_column, test_data_index, transform_val, task_column,
                                   fairness, attribute_columns, absolute_path, split_columns)
    return train_data, val_data, test_data, samples_per_cls


def build_dataset(args):
    transform_train = build_transform('train', args)
    transform_val = build_transform('val', args)
    if args.out_eval:
        return private_Split_Data(data_path=args.data_path, out_eval=True, img_path_column=args.img_path_column, task_column=args.task_column, label_path=args.label_file_path, transform_train=transform_train,
                                  transform_val=transform_val, fairness=args.fairness, attribute_columns=args.attribute_columns, split_columns=args.split_column, absolute_path=args.absolute_path)
    else:
        return private_Split_Data(data_path=args.data_path, img_path_column=args.img_path_column, task_column=args.task_column, label_path=args.label_file_path, transform_train=transform_train,
                                      transform_val=transform_val, fairness=args.fairness, attribute_columns=args.attribute_columns, split_columns=args.split_column, absolute_path=args.absolute_path)


def build_transform(is_train, args):
    mean = IMAGENET_DEFAULT_MEAN
    std = IMAGENET_DEFAULT_STD
    # train transform
    if is_train == 'train':
        # this should always dispatch to transforms_imagenet_train
        transform = create_transform(
            input_size=args.input_size,
            is_training=True,
            color_jitter=args.color_jitter,
            auto_augment=args.aa,
            interpolation='bicubic',
            re_prob=args.reprob,
            re_mode=args.remode,
            re_count=args.recount,
            mean=mean,
            std=std,
        )
        return transform

    # eval transform
    t = []
    if args.input_size <= 224:
        crop_pct = 224 / 256
    else:
        crop_pct = 1.0
    size = int(args.input_size / crop_pct)
    t.append(
        transforms.Resize(size, interpolation=transforms.InterpolationMode.BICUBIC),
    )
    t.append(transforms.CenterCrop(args.input_size))
    t.append(transforms.ToTensor())
    t.append(transforms.Normalize(mean, std))
    return transforms.Compose(t)
