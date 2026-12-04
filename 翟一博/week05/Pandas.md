# DataFrame 数据检查

> 聚焦「拿到数据后怎么体检」，不含清洗操作。每个知识点 = 函数 + 用途 + 示例。

数据检查发生在清洗之前：

```text
CSV → pd.read_csv() → DataFrame → 【数据检查】→ 数据清洗 → .values → 模型
```

---

## 一、结构检查：这张表长什么样

### `df.shape`
- **用途**：看行列数。
```python
df.shape        # (5, 4) → 5 行 4 列
df.shape[0]     # 行数
df.shape[1]     # 列数
```

### `df.info()`
- **用途**：一次性看行数、列名、**每列非空数量**、**数据类型**、内存占用。是体检最该先跑的一行。
```python
df.info()
# Non-Null Count 比总行数少 → 该列有缺失
# Dtype 是 object / int64 / float64
```

### `df.dtypes`
- **用途**：只看每列数据类型。
```python
df.dtypes
# 姓名    object
# 年龄     int64
# 城市    object
# 工资     int64
```

### `df.columns` / `df.index` / `len(df)`
```python
df.columns        # 列名
df.index          # 行索引
list(df.columns)  # 列名转列表
len(df)           # 行数
```

---

## 二、内容抽样：里面装了什么

### `df.head(n)` / `df.tail(n)` / `df.sample(n)`
```python
df.head(3)          # 前 3 行（默认 5）
df.tail(3)          # 后 3 行
df.sample(3)        # 随机抽 3 行
df.sample(frac=0.2) # 按 20% 比例抽
```
- **用途**：快速看数据长啥样。大表别 `print(df)` 全量打印，用抽样。

---

## 三、缺失值检查

### `df.isnull().sum()`
- **用途**：每列缺失值数量。
```python
df.isnull().sum()
# 姓名    0
# 年龄    1
# 城市    0
# 工资    0
```
> 原理：`isnull()` 标 True/False，`True=1`、`False=0`，`sum()` 按列求和。

### 缺失比例 / 是否有缺失
```python
df.isnull().sum() / len(df)     # 每列缺失占比
df.isnull().any()               # 每列是否含缺失（bool）
df.isnull().any().any()         # 整张表是否有任何缺失（bool）
df.isnull().sum().sum()         # 全表缺失总数
```

### 缺失行定位
```python
df[df.isnull().any(axis=1)]     # 含缺失的行
df[df['年龄'].isnull()]         # 某列缺失的具体行
```

### 同义函数
```python
df.isna()       # 等价 isnull()
df.notnull()    # 非空标记（isnull 取反）
```

---

## 四、重复值检查

### `df.duplicated()`
- **用途**：标出重复行（返回 bool），配合 `sum()` 数重复。
```python
df.duplicated()                     # 每行是否重复
df.duplicated().sum()               # 重复行数量
df.duplicated(subset=['姓名'])      # 只看某列判断重复
df.duplicated(keep=False)           # 所有重复行都标 True（默认 keep='first' 只标后面的）
```

> 注意：`duplicated()` 默认只把「从第二行起」的重复标 True，`sum()` 数是「多出来的重复行数」，不是重复组数。

---

## 五、统计摘要：分布概况

### `df.describe()`
- **用途**：数值列的五数概括（count/mean/std/min/25%/50%/75%/max）。
```python
df.describe()
```
检查用途：
- `count` 比总行数小 → 该列有缺失
- `min/max` 离谱（如年龄 999）→ 异常值
- `mean` 与 `50%`（中位数）差距大 → 分布偏斜

### `df.describe(include='object')`
- **用途**：类别列统计（count/unique/top/freq）。
```python
df.describe(include='object')
#       姓名  城市
# count    5   5
# unique   5   2
# top     张三  北京
# freq     1   3
```
- `include='all'` → 数值 + 类别一起出。

### 单列快速统计
```python
df['工资'].mean()
df['工资'].median()
df['工资'].std()
df['工资'].min(), df['工资'].max()
df['工资'].quantile([0.25, 0.5, 0.75])
```

---

## 六、类别分布检查

### `df['列'].value_counts()`
- **用途**：每个值出现次数，查类别是否极度不平衡。
```python
df['城市'].value_counts()
# 北京    3
# 上海    2

df['城市'].value_counts(normalize=True)  # 占比
# 北京    0.6
# 上海    0.4
```

### `df['列'].unique()` / `df['列'].nunique()`
```python
df['城市'].unique()      # array(['北京', '上海'])  具体唯一值
df['城市'].nunique()     # 2  唯一值个数
df.nunique()             # 每列唯一值个数（整表）
```

### 多列组合计数
```python
df[['城市', '年龄']].value_counts()
```

---

## 七、异常值检查

### 分位数 + IQR 圈异常
```python
q1 = df['工资'].quantile(0.25)
q3 = df['工资'].quantile(0.75)
iqr = q3 - q1
low, high = q1 - 1.5*iqr, q3 + 1.5*iqr
df[(df['工资'] < low) | (df['工资'] > high)]   # 疑似异常行
```

### `nlargest` / `nsmallest` 看极端值
```python
df.nlargest(3, '工资')      # 工资最高 3 行
df.nsmallest(3, '工资')     # 最低 3 行
```

---

## 八、特征相关性检查

### `df.corr()`
- **用途**：数值列相关性矩阵，值域 [-1, 1]，查特征共线性。
```python
df[['年龄', '工资']].corr()
```
- 接近 `1` 强正相关，接近 `-1` 强负相关，接近 `0` 无关。
- 只能算数值列；类别列需先编码。

---

## 九、显示设置（让检查看得全）

```python
import pandas as pd
pd.set_option('display.max_rows', 100)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)
pd.set_option('display.float_format', '{:.2f}'.format)
```
> 不设置的话，`describe()` / `value_counts()` 会被折叠成 `...`，看不全。

---

## 十、检查清单（拿到数据直接跑）

```python
import pandas as pd
pd.set_option('display.max_columns', None)

df = pd.read_csv('data.csv')

# 1. 结构
print(df.shape)
print(df.info())
print(df.head())
print(df.sample(3))

# 2. 缺失
print(df.isnull().sum())
print(df.isnull().sum() / len(df))

# 3. 重复
print(df.duplicated().sum())

# 4. 统计 / 分布
print(df.describe())
print(df.describe(include='object'))
print(df['城市'].value_counts())

# 5. 异常
print(df.nlargest(3, '工资'))
print(df.nsmallest(3, '工资'))
```

---

## 十一、速查表

| 想检查什么 | 用什么 |
|---|---|
| 行列数 | `df.shape` / `len(df)` |
| 结构 + 类型 + 非空数（一次看全） | `df.info()` |
| 每列类型 | `df.dtypes` |
| 列名 / 行索引 | `df.columns` / `df.index` |
| 前 / 后 / 随机样本 | `head()` / `tail()` / `sample()` |
| 每列缺失数 / 占比 | `isnull().sum()` / `/len(df)` |
| 缺失行定位 | `df[df.isnull().any(axis=1)]` |
| 重复行数 | `duplicated().sum()` |
| 数值列统计摘要 | `df.describe()` |
| 类别列统计 | `describe(include='object')` |
| 类别分布 | `value_counts()` |
| 唯一值 | `unique()` / `nunique()` |
| 极端值 | `nlargest()` / `nsmallest()` / 分位数 |
| 特征相关性 | `df.corr()` |
| 显示调全 | `pd.set_option(...)` |

---

## 十二、检查阶段的易错点

1. **先检查后清洗**：先看 `isnull().sum()` 等问题，再决定 `dropna` / `fillna`，别一上来就删。
2. `describe()` 默认只统计数值列，类别列要加 `include='object'`。
3. `info()` 的 `Non-Null Count` 直接暴露缺失。
4. `value_counts()` 是 **Series 方法**，写 `df['列'].value_counts()`；整表多列用 `df[['列']].value_counts()`。
5. `duplicated()` 默认 `keep='first'`，`sum()` 是「多出来的重复行数」。
6. `corr()` 只算数值列，类别列要先编码。
7. 大表别 `print(df)` 全量打印，用 `head` / `sample` / `describe`。
