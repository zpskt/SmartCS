"""
意图识别与表单交互功能测试脚本
"""
import requests
import json

BASE_URL = "http://localhost:8000"


def test_intent_recognition():
    """测试意图识别"""
    print("=" * 60)
    print("测试1: 意图识别")
    print("=" * 60)
    
    test_cases = [
        "我要生成门体配置SQL",
        "帮我创建SQL语句",
        "需要插入门体数据",
        "今天天气怎么样",  # 应该识别为普通聊天
        "查询知识库",  # 应该识别为普通聊天
    ]
    
    for message in test_cases:
        print(f"\n用户输入: {message}")
        
        response = requests.post(
            f"{BASE_URL}/api/intent/recognize",
            json={"message": message},
            headers={"Authorization": "Bearer test_token"}
        )
        
        if response.status_code == 200:
            result = response.json()
            print(f"  意图类型: {result['intent_type']}")
            print(f"  置信度: {result['confidence']:.2f}")
            if result.get('tool_name'):
                print(f"  工具名称: {result['tool_name']}")
            if result.get('message'):
                print(f"  提示信息: {result['message']}")
        else:
            print(f"  ❌ 请求失败: {response.status_code}")
            print(f"  错误信息: {response.text}")


def test_tool_execution():
    """测试工具执行"""
    print("\n" + "=" * 60)
    print("测试2: 工具执行")
    print("=" * 60)
    
    test_data = {
        "tool_name": "generate_insert_sql",
        "parameters": {
            "device_model": "M001",
            "product_code": "PC001",
            "is_special": False,
            "status_role": "门体1 door1status 门体2 door2status",
            "alarm_role": "门体1 door1alarm 门体2 door2alarm"
        }
    }
    
    print(f"\n执行工具: {test_data['tool_name']}")
    print(f"参数: {json.dumps(test_data['parameters'], ensure_ascii=False, indent=2)}")
    
    response = requests.post(
        f"{BASE_URL}/api/tools/execute",
        json=test_data,
        headers={"Authorization": "Bearer test_token"}
    )
    
    if response.status_code == 200:
        result = response.json()
        print(f"\n✅ 执行成功!")
        print(f"结果:\n{result.get('result', '无结果')}")
    else:
        print(f"\n❌ 执行失败: {response.status_code}")
        print(f"错误信息: {response.text}")


def test_invalid_tool():
    """测试无效工具"""
    print("\n" + "=" * 60)
    print("测试3: 无效工具处理")
    print("=" * 60)
    
    test_data = {
        "tool_name": "non_existent_tool",
        "parameters": {}
    }
    
    print(f"\n执行不存在的工具: {test_data['tool_name']}")
    
    response = requests.post(
        f"{BASE_URL}/api/tools/execute",
        json=test_data,
        headers={"Authorization": "Bearer test_token"}
    )
    
    print(f"状态码: {response.status_code}")
    if response.status_code != 200:
        result = response.json()
        print(f"错误信息: {result.get('detail', '未知错误')}")


def main():
    """运行所有测试"""
    print("\n🧪 开始测试意图识别与表单交互功能\n")
    
    try:
        test_intent_recognition()
        test_tool_execution()
        test_invalid_tool()
        
        print("\n" + "=" * 60)
        print("✅ 所有测试完成!")
        print("=" * 60)
        
    except requests.exceptions.ConnectionError:
        print("\n❌ 无法连接到服务器，请确保后端服务已启动")
        print(f"   运行: python api_server.py")
    except Exception as e:
        print(f"\n❌ 测试过程中出现错误: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
