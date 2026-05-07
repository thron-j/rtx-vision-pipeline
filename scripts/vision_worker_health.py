import asyncio, sys
sys.path.insert(0, ".")
from app.database import get_db_context
from sqlalchemy import text

async def main():
    async with get_db_context() as db:
        # Processing items + leased_at age
        r = await db.execute(text("""
          SELECT slug,
                 ai_analysis->'local_vision'->>'state' AS state,
                 ai_analysis->'local_vision'->>'worker_name' AS worker,
                 ai_analysis->'local_vision'->>'leased_at' AS leased_at,
                 ai_analysis->'local_vision'->>'lease_expires_at' AS lease_expires
          FROM products
          WHERE status='active'
            AND ai_analysis->'local_vision'->>'state' = 'processing'
          ORDER BY ai_analysis->'local_vision'->>'leased_at' DESC
          LIMIT 10
        """))
        print('=== currently processing (10 most recent) ===')
        for row in r.mappings():
            print(f"  {row['slug'][:60]} worker={row['worker']} leased={row['leased_at']}")

        # Most recent completed_at
        r = await db.execute(text("""
          SELECT slug,
                 ai_analysis->'local_vision'->>'completed_at' AS completed_at
          FROM products
          WHERE status='active'
            AND ai_analysis->'local_vision'->>'completed_at' IS NOT NULL
          ORDER BY ai_analysis->'local_vision'->>'completed_at' DESC
          LIMIT 5
        """))
        print('\n=== 5 most recently completed ===')
        for row in r.mappings():
            print(f"  {row['completed_at']} {row['slug'][:60]}")

        # Pending count by queue_reason
        r = await db.execute(text("""
          SELECT ai_analysis->'local_vision'->>'queue_reason' AS reason, COUNT(*) c
          FROM products
          WHERE status='active'
            AND ai_analysis->'local_vision'->>'state' = 'pending'
          GROUP BY 1 ORDER BY c DESC LIMIT 10
        """))
        print('\n=== pending by queue_reason ===')
        for row in r:
            print(f"  {row[1]:>4} {row[0]}")

asyncio.run(main())
