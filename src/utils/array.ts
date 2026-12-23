export const maskArray = (data) => {
	return data.map((array, index) => {
		let newArray = new Array(array.length).fill(-Infinity);
		for (let i = 0; i <= index && i < array.length; i++) {
			newArray[i] = array[i];
		}
		return newArray;
	});
};
