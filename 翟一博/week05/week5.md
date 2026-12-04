# 第五周周报

> 学习《Python机器学习 实践指南》
>
> 

## 1. 第一章：Python 机器学习的生态系统 

 1. 数据科学/机器学习的工作流程（六步）：获取，检查和探索，清理和准备，建模，评估，部署

 2. Python 库和功能：

    - 1.获取（库：requests）

      > ```python
      > import requests
      > 
      > # GET 请求
      > r = requests.get("https://api.github.com")
      > print(r.status_code)   # HTTP 状态码
      > 					   #（int）200 成功、404 找不到、500 服务器错误、403 禁止访问
      > print(r.text)          # 把响应体当成字符串返回（会自动按推测的编码解码）
      > print(r.json())        # 把响应体按 JSON 解析成 Python 对象（一般是 dict 或 list）
      > 					   #前提是服务器返回的确实是 JSON，否则会抛 JSONDecodeError
      > # POST 请求
      > r = requests.post("https://httpbin.org/post", data={"name": "张三"})
      >   #date=... 表示以表单的格式提交这个字典
      >   #json=... 表示以json的格式提交 
      >   #"以表单形式提交"就是 把字典序列化成 key=value&key=value 的字符串放进请求体（字符串之间用 & 连接），并声明 Content-Type: application/x-www-form-urlencoded，让服务器按这个约定去解析
      > ```

    - 2.检查

      - 1．Jupyter 记事本

      - 2．Pandas

        > 在 Pandas 的术语中，数据列称为系列（Series），而表格称为 数据框（DateFrame）

        


