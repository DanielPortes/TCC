# File: scripts/utils/manage_queue.py
import asyncio
import sys
from prefect.client import get_client
from prefect.states import Cancelled


async def nuke_queue():
    """Cancela todas as execuções pendentes, agendadas ou rodando."""
    print("--> 🚑 Conectando ao Prefect Client para limpar a fila...")
    async with get_client() as client:
        # Busca runs que não estão em estado terminal
        runs = await client.read_flow_runs(
            flow_run_filter=dict(
                state=dict(type=['SCHEDULED', 'PENDING', 'RUNNING', 'LATE'])
            )
        )

        if not runs:
            print("--> ✅ Nenhuma execução pendente encontrada.")
            return

        print(f"--> ⚠️  Encontradas {len(runs)} execuções para cancelar.")
        for run in runs:
            try:
                print(f"    🚫 Cancelando: {run.name} ({run.id})")
                await client.set_flow_run_state(run.id, Cancelled())
            except Exception as e:
                print(f"    ❌ Erro ao cancelar {run.name}: {e}")


if __name__ == "__main__":
    try:
        asyncio.run(nuke_queue())
        print("--> 🧹 Limpeza concluída com sucesso.")
    except Exception as e:
        print(f"--> 💥 Erro fatal no script de limpeza: {e}")
        sys.exit(1)