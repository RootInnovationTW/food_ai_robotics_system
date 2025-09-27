from web3 import Web3
import time, json

class BlockchainLogger:
    def __init__(self, provider_url, private_key, contract_address, abi):
        self.web3 = Web3(Web3.HTTPProvider(provider_url))
        self.account = self.web3.eth.account.from_key(private_key)
        self.contract = self.web3.eth.contract(address=self.web3.to_checksum_address(contract_address), abi=abi)

    def log_food(self, batch_id, result):
        tx = self.contract.functions.recordInspection(
            batch_id, result, int(time.time())
        ).build_transaction({
            "from": self.account.address,
            "nonce": self.web3.eth.get_transaction_count(self.account.address),
            "gas": 200000,
            "gasPrice": self.web3.eth.gas_price
        })
        signed_tx = self.web3.eth.account.sign_transaction(tx, self.account.key)
        tx_hash = self.web3.eth.send_raw_transaction(signed_tx.rawTransaction)
        print(f"📦 已上鏈: {self.web3.to_hex(tx_hash)}")
