#!/bin/bash
# run mqtest over several shapes with one shared instantiation list (compiled once); holds the GPU lock throughout
cd /work/muse_bf16_proj
export MQ_LIST_DEF='X(4,2,4,4,5,1,256) X(4,2,6,2,8,1,256) X(4,2,4,2,8,1,256) X(4,1,8,4,7,1,256) X(4,1,12,4,7,1,256) X(4,1,8,2,14,1,256) X(4,1,12,2,14,1,256) X(4,1,14,2,14,1,256) X(2,2,4,4,6,1,256) X(2,2,6,2,10,1,256) X(2,1,8,4,8,1,256) X(2,1,12,2,16,1,256) X(2,2,4,2,10,1,256)'
python scratch/mq/mqtest.py unpooler 32 4,2,4,4,5,1,256 4,2,6,2,8,1,256 4,2,4,2,8,1,256
python scratch/mq/mqtest.py pooler 32 4,1,8,4,7,1,256 4,1,12,4,7,1,256 4,1,8,2,14,1,256 4,1,12,2,14,1,256 4,1,14,2,14,1,256
python scratch/mq/mqtest.py o 32 4,2,4,2,8,1,256 4,2,6,2,8,1,256
python scratch/mq/mqtest.py unpooler 16 2,2,4,4,6,1,256 2,2,6,2,10,1,256
python scratch/mq/mqtest.py pooler 16 2,1,8,4,8,1,256 2,1,12,2,16,1,256
python scratch/mq/mqtest.py o 16 2,2,4,2,10,1,256
