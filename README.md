# 数据分析方法四次实验

对外经济贸易大学 数据分析方法课程实验代码。课程原始数据、隐藏标签及模型权重不在此代码仓库中；复现时请使用教师提供的原始学生包，以及已有 checkpoint（实验四）。

## 实验一 Titanic 数据处理与逻辑回归
将教师提供的 titanic_student_train_polluted.csv、titanic_student_test_polluted.csv 放入 experiment_01。
在该目录运行 python titanic.py 生成第二候选和第三备用预测；python compare_gd.py 复算三种梯度下降与交叉验证结果并保存损失曲线。results.json 和 gd_curves.png 为本次补充复算输出。

## 实验二 Titanic 的 KNN 与神经网络
在 experiment_02 运行 python titanic_knn_ann.py --help 查看输入参数；提供教师发放的污染训练/测试 CSV 和对应的测试标签（仅用于评估）。results.json 保存原实验的实际结果。

## 实验三 长尾图像分类
将 student_package 解压到 experiment_03/student_package，执行 python experiment_resnet_cv.py 35 0.75 复算五折 OOF；python train_resnet_v2_ensemble.py 生成第二次候选。validation_metrics_v2.json 和 resnet_cv_summary.json 为原始验证记录。隐藏测试分数不包含在 OOF 指标中。

## 实验四 油温时间序列预测
将教师原始数据解压到 experiment_04/data/学生包。将原 checkpoint 的 adaptive_coef.npy、nn_model.npz、res_nn_model.npz 及三份 *_val.npy 放入 experiment_04。运行 python predict_new.py 后运行 python finalize.py 生成预测 CSV。python verify_validation.py 复核四种方案的验证 MAE。训练脚本 optimize.py、physical.py、adaptive.py、nn.py、residual_nn.py 保留原始逻辑。

## 运行环境
Python 3.10+；依赖见 requirements.txt。原报告中的版本与补充复现实验环境分别记录；不同环境数值可能有轻微差异。
