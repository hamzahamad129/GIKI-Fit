document.addEventListener('DOMContentLoaded', () => {
    const form = document.getElementById('simulation-form');
    const heroSection = document.getElementById('hero-section');
    const loadingSection = document.getElementById('loading-section');
    const resultsSection = document.getElementById('results-section');
    
    const loadingText = document.getElementById('loading-text');
    const progressFill = document.getElementById('progress-fill');
    const resetBtn = document.getElementById('reset-btn');
    const mealPlanContainer = document.getElementById('meal-plan-container');

    form.addEventListener('submit', (e) => {
        e.preventDefault();
        
        // Get user inputs to slightly customize the fake result
        const weight = document.getElementById('weight').value;
        const goal = document.getElementById('goal').value;
        
        // Start simulation
        heroSection.classList.add('hidden');
        loadingSection.classList.remove('hidden');
        
        runSimulation(weight, goal);
    });

    function runSimulation(weight, goal) {
        // Step 1: Preprocessing
        setTimeout(() => {
            loadingText.innerText = "Cleaning Data & Extracting Features...";
            progressFill.style.width = "25%";
        }, 500);

        // Step 2: KNN
        setTimeout(() => {
            loadingText.innerHTML = "Finding Nearest Neighbors <span class='highlight'>(k=3)</span>...";
            progressFill.style.width = "50%";
        }, 1500);

        // Step 3: Knapsack
        setTimeout(() => {
            loadingText.innerText = "Running Greedy Knapsack Optimization...";
            progressFill.style.width = "85%";
        }, 2500);

        // Final: Show Results
        setTimeout(() => {
            progressFill.style.width = "100%";
            setTimeout(() => {
                loadingSection.classList.add('hidden');
                resultsSection.classList.remove('hidden');
                renderResults(weight, goal);
            }, 400);
        }, 3500);
    }

    function renderResults(weight, goal) {
        // Hardcoded realistic macros based on goal
        let cal = goal === 'bulk' ? 2900 : goal === 'cut' ? 1900 : 2400;
        let pro = Math.round(weight * 2.2); // roughly 2.2g per kg
        
        // Add a little randomness based on weight
        cal += Math.floor(weight * 5);

        document.getElementById('res-cal').innerText = cal;
        document.getElementById('res-pro').innerText = pro;
        document.getElementById('res-carb').innerText = Math.round(cal * 0.4 / 4);
        document.getElementById('res-fat').innerText = Math.round(cal * 0.25 / 9);

        // Realistic Meal Plan Data (simulating the python output)
        const mealData = [
            {
                name: "Breakfast",
                time: "07:00–09:00",
                targetCal: Math.round(cal * 0.3),
                targetPro: Math.round(pro * 0.3),
                items: [
                    { name: "Cheese Omelette + Paratha", loc: "Mess", cal: 480, pro: 18, price: 90 },
                    { name: "Tea", loc: "Mess", cal: 60, pro: 4, price: 0 }
                ]
            },
            {
                name: "Lunch",
                time: "12:00–14:00",
                targetCal: Math.round(cal * 0.4),
                targetPro: Math.round(pro * 0.4),
                items: [
                    { name: "Chicken Tikka", loc: "TUC", cal: 380, pro: 42, price: 350 },
                    { name: "Roti (2x)", loc: "Cafe", cal: 240, pro: 8, price: 60 }
                ]
            },
            {
                name: "Dinner",
                time: "19:00–21:00",
                targetCal: Math.round(cal * 0.3),
                targetPro: Math.round(pro * 0.3),
                items: [
                    { name: "Chicken Steam Roast", loc: "Mess", cal: 420, pro: 38, price: 120 },
                    { name: "Brown Rice", loc: "Mess", cal: 200, pro: 6, price: 0 }
                ]
            }
        ];

        // If cutting, remove breakfast
        if (goal === 'cut') mealData.shift();

        // Render HTML
        let html = '';
        let totalCost = 0;

        mealData.forEach(meal => {
            let itemsHtml = '';
            let mealCal = 0;
            let mealPro = 0;

            meal.items.forEach(item => {
                mealCal += item.cal;
                mealPro += item.pro;
                totalCost += item.price;

                itemsHtml += `
                    <div class="food-item">
                        <div>
                            <span class="food-name">${item.name}</span>
                            <span class="food-loc">${item.loc}</span>
                        </div>
                        <div class="food-macros">
                            <span>${item.cal} kcal</span>
                            <span>${item.pro}g prot</span>
                            <span class="food-price">PKR ${item.price}</span>
                        </div>
                    </div>
                `;
            });

            html += `
                <div class="meal-card">
                    <div class="meal-header">
                        <h3 class="meal-title">${meal.name}</h3>
                        <span class="meal-stats">Target: ${meal.targetCal} kcal | ${meal.targetPro}g protein</span>
                    </div>
                    <div class="meal-items">
                        ${itemsHtml}
                    </div>
                    <div class="meal-footer" style="margin-top: 1rem; text-align: right; font-weight: bold; color: var(--accent);">
                        Meal Total: ${mealCal} kcal | ${mealPro}g pro
                    </div>
                </div>
            `;
        });

        // Add daily summary
        html += `
            <div style="text-align: right; padding-top: 1rem; border-top: 1px solid rgba(255,255,255,0.1);">
                <h3 style="font-family: var(--font-heading); color: var(--text-muted);">ESTIMATED DAILY COST: <span style="color: var(--accent); font-size: 2rem;">PKR ${totalCost}</span></h3>
            </div>
        `;

        mealPlanContainer.innerHTML = html;
    }

    resetBtn.addEventListener('click', () => {
        resultsSection.classList.add('hidden');
        heroSection.classList.remove('hidden');
        progressFill.style.width = "0%";
        loadingText.innerText = "Initializing Models...";
        form.reset();
    });
});
